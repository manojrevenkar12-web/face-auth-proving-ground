"""Training for the embedder (ArcFace-style margin loss over identities) and the PAD classifier.

Every run writes the weights and a model card (recipe, data hash, parameter count, MACs, training loss curve)
under models/. Weights are small and committed, so evaluation reproduces without retraining.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from fap.config import Config
from fap.models.nets import Embedder, MarginHead, PadNet, macs, to_tensor
from fap.rng import stream
from fap.world.dataset import KINDS, Images, get


def recipe(cfg: Config, name: str) -> dict[str, Any]:
    return {**cfg.train["base"], **cfg.train["embedders"][name]}


def _augment(x: torch.Tensor, g: torch.Generator, low_light: float) -> torch.Tensor:
    n = x.shape[0]
    gain = 1 + (torch.rand(n, 1, 1, 1, generator=g) - 0.5) * 0.2
    x = (x + 1) * gain - 1
    if low_light > 0:
        dark = torch.rand(n, 1, 1, 1, generator=g) < low_light
        level = 0.35 + 0.25 * torch.rand(n, 1, 1, 1, generator=g)
        noisy = (x + 1) * level - 1 + torch.randn(x.shape, generator=g) * 0.06
        x = torch.where(dark, noisy, x)
    dx, dy = (torch.randint(-2, 3, (2,), generator=g)).tolist()
    return torch.roll(x, shifts=(dy, dx), dims=(2, 3)).clamp(-1, 1)


def data_hash(ds: Images) -> str:
    h = hashlib.sha256(ds.x[:: max(1, len(ds.x) // 512)].tobytes())
    h.update(ds.uid.tobytes())
    return h.hexdigest()[:16]


def train_embedder(cfg: Config, name: str, log=print) -> tuple[Embedder, dict[str, Any]]:
    r = recipe(cfg, name)
    torch.manual_seed(r["seed"])
    tg = torch.Generator().manual_seed(r["seed"])
    ds = get(cfg, "dev", "train")
    ds = ds.take(ds.kind == KINDS.index("live"))
    if r.get("drop_dark_share"):
        g = stream(r["seed"], f"drop:{name}")
        dark_ids = np.unique(ds.uid[ds.tone == 2])
        drop = set(g.choice(dark_ids, int(len(dark_ids) * r["drop_dark_share"]), replace=False).tolist())
        ds = ds.take(~np.isin(ds.uid, list(drop)))
    ids = np.unique(ds.uid)
    y_all = torch.from_numpy(np.searchsorted(ids, ds.uid)).long()
    x_all = to_tensor(ds.x)
    model = Embedder(r["width"], r["dim"], cfg.world["image_size"])
    head = MarginHead(r["dim"], len(ids), r["scale"], r["margin"])
    teacher = load_embedder(cfg, r["distill_from"]) if r.get("distill_from") else None
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params, lr=r["lr"], momentum=0.9, weight_decay=r["weight_decay"], nesterov=True)
    steps = r["epochs"] * int(np.ceil(len(x_all) / r["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, r["lr"], total_steps=steps, pct_start=0.15)
    curve = []
    t0 = time.time()
    for ep in range(r["epochs"]):
        model.train()
        perm = torch.randperm(len(x_all), generator=tg)
        tot, cnt, correct = 0.0, 0, 0
        for i in range(0, len(perm), r["batch"]):
            b = perm[i : i + r["batch"]]
            if len(b) < 8:
                continue
            x = _augment(x_all[b], tg, r["low_light_aug"])
            emb = model(x)
            logits = head(emb, y_all[b])
            loss = F.cross_entropy(logits, y_all[b])
            if teacher is not None:
                # knowledge distillation: pull the small model's embedding towards the large model's
                with torch.no_grad():
                    t_emb = F.normalize(teacher(x), dim=1)
                loss = loss + r["distill_weight"] * (1 - (F.normalize(emb, dim=1) * t_emb).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(b)
            cnt += len(b)
            correct += int((logits.argmax(1) == y_all[b]).sum())
        curve.append(round(tot / cnt, 4))
        log(f"  {name} epoch {ep + 1}/{r['epochs']} loss {tot / cnt:.3f} train-acc {correct / cnt:.3f}")
    model.eval()
    card = {
        "name": name,
        "kind": "embedder",
        "recipe": r,
        "train_identities": len(ids),
        "train_images": len(x_all),
        "data_hash": data_hash(ds),
        "params": sum(p.numel() for p in model.parameters()),
        "macs": macs(model, cfg.world["image_size"]),
        "loss_curve": curve,
        "train_seconds": round(time.time() - t0, 1),
    }
    return model, card


def train_pad(cfg: Config, log=print) -> tuple[PadNet, dict[str, Any]]:
    r = cfg.train["pad"]
    torch.manual_seed(r["seed"])
    tg = torch.Generator().manual_seed(r["seed"] + 1)
    ds = get(cfg, "dev", "train")
    keep = ds.kind != KINDS.index("mask")
    ds = ds.take(keep)
    x_all, y_all = to_tensor(ds.x), torch.from_numpy(ds.kind).long()
    counts = torch.bincount(y_all, minlength=3).float()
    weight = counts.sum() / (3 * counts)
    model = PadNet(r["width"])
    opt = torch.optim.SGD(model.parameters(), lr=r["lr"], momentum=0.9, weight_decay=r["weight_decay"])
    steps = r["epochs"] * int(np.ceil(len(x_all) / r["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, r["lr"], total_steps=steps, pct_start=0.15)
    curve = []
    t0 = time.time()
    for ep in range(r["epochs"]):
        model.train()
        perm = torch.randperm(len(x_all), generator=tg)
        tot, cnt = 0.0, 0
        for i in range(0, len(perm), r["batch"]):
            b = perm[i : i + r["batch"]]
            if len(b) < 8:
                continue
            x = _augment(x_all[b], tg, 0.3)
            loss = F.cross_entropy(model(x)[0], y_all[b], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(b)
            cnt += len(b)
        curve.append(round(tot / cnt, 4))
        log(f"  pad epoch {ep + 1}/{r['epochs']} loss {tot / cnt:.3f}")
    model.eval()
    card = {
        "name": "pad",
        "kind": "pad",
        "recipe": r,
        "train_images": len(x_all),
        "class_counts": counts.int().tolist(),
        "data_hash": data_hash(ds),
        "params": sum(p.numel() for p in model.parameters()),
        "macs": macs(model, cfg.world["image_size"]),
        "loss_curve": curve,
        "train_seconds": round(time.time() - t0, 1),
    }
    return model, card


def save(root: Path, model: torch.nn.Module, card: dict[str, Any]) -> None:
    d = root / "models"
    d.mkdir(exist_ok=True)
    torch.save(model.state_dict(), d / f"{card['name']}.pt")
    (d / f"{card['name']}.json").write_text(json.dumps(card, indent=1) + "\n")


def load_embedder(cfg: Config, name: str) -> Embedder:
    r = recipe(cfg, name)
    m = Embedder(r["width"], r["dim"], cfg.world["image_size"])
    m.load_state_dict(torch.load(cfg.root / "models" / f"{name}.pt", weights_only=True))
    return m.eval()


def load_pad(cfg: Config) -> PadNet:
    m = PadNet(cfg.train["pad"]["width"])
    m.load_state_dict(torch.load(cfg.root / "models" / "pad.pt", weights_only=True))
    return m.eval()


@torch.no_grad()
def embed(model: torch.nn.Module, x_uint8: np.ndarray, batch: int = 512) -> np.ndarray:
    out = [F.normalize(model(to_tensor(x_uint8[i : i + batch])), dim=1).numpy() for i in range(0, len(x_uint8), batch)]
    return np.concatenate(out) if out else np.zeros((0, 128), np.float32)


@torch.no_grad()
def pad_scores(model: torch.nn.Module, x_uint8: np.ndarray, batch: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Attack score (1 - p_live) and the penultimate features (for novelty monitoring)."""
    scores, feats = [], []
    for i in range(0, len(x_uint8), batch):
        t = to_tensor(x_uint8[i : i + batch])
        logits, f = model(t)
        scores.append(1 - F.softmax(logits, 1)[:, 0].numpy())
        feats.append(f.numpy())
    return np.concatenate(scores), np.concatenate(feats)


def load_card(cfg: Config, name: str) -> dict[str, Any]:
    return json.loads((cfg.root / "models" / f"{name}.json").read_text())
