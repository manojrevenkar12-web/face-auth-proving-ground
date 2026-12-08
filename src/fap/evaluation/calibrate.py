"""Everything fitted after training, on dev data only, and frozen into models/operating_points.json.

- the int8 embedders and PAD network (calibrated on dev calibration captures)
- the classical PAD model (hand features, fitted on a sample of dev training images)
- the hybrid PAD model (hand features plus the CNN score, fitted on half A of dev calibration identities)
- the quality gate (predicts a failed match from capture quality, fitted on half A)
- thresholds: matcher at the target FMR (all dev calibration identities), PAD at the target BPCER (half B),
  quality gate at the retake budget (half B), and the impostor tail for the duplicate check

Held-out worlds reuse all of it unchanged: nothing is refitted or re-thresholded on held-out data.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch

from fap.config import Config
from fap.dedup.scale import fit_tail
from fap.evaluation import metrics
from fap.models import linear, quantize, train
from fap.quality import measures
from fap.rng import stream
from fap.world.dataset import DEVICES, KINDS, Images, get, render

PAD_DESIGNS = ("classical", "cnn", "hybrid")


def halves(ds: Images) -> tuple[np.ndarray, np.ndarray]:
    a = ds.uid % 2 == 0
    return a, ~a


CALIB_IDENTITIES = 60  # the first dev calibration identities: enough for 512 live and 512 mixed images


def calibration_images(cfg: Config) -> Images:
    """The int8 calibration images, rendered in memory so the service needs no data folder.

    Rendering is deterministic per identity, so these are exactly the first images of the cached dev
    calibration set, and the study and the service build identical int8 models.
    """
    return render(
        cfg, "dev", "calib", ("print", "replay", "mask"), cfg.world["captures"]["eval_selfies"], limit=CALIB_IDENTITIES
    )


def int8_models(cfg: Config, names: list[str]) -> dict[str, torch.nn.Module]:
    calib = calibration_images(cfg)
    live = calib.x[calib.kind == 0][:512]
    out = {n: quantize.int8(train.load_embedder(cfg, n), live) for n in names}
    out["pad"] = quantize.int8(train.load_pad(cfg), calib.x[:512])
    return out


def pad_inputs(pad_model: torch.nn.Module, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CNN attack score, CNN pooled features and hand features for a batch of uint8 BGR images."""
    cnn, feats = train.pad_scores(pad_model, x)
    hand = measures.batch(measures.pad_features, x)
    return cnn, feats, hand


def novelty_inputs(feats: np.ndarray, hand: np.ndarray) -> np.ndarray:
    """What the novelty monitor measures distance on: the PAD network's pooled features and the hand features."""
    return np.column_stack([feats, hand])


def pad_score(design: str, models: dict[str, Any], cnn: np.ndarray, hand: np.ndarray) -> np.ndarray:
    if design == "cnn":
        return cnn
    if design == "classical":
        return models["classical"].prob(hand)
    logit = np.log(np.clip(cnn, 1e-6, 1 - 1e-6) / np.clip(1 - cnn, 1e-6, 1))
    return models["hybrid"].prob(np.column_stack([hand, logit]))


def fit(cfg: Config, embedders: list[str], log=print) -> dict[str, Any]:
    torch.set_num_threads(1)
    pol = cfg.policy
    q = int8_models(cfg, embedders)
    calib = get(cfg, "dev", "calib")
    a, b = halves(calib)
    # classical PAD on a sample of training images (no mask: it is never in training)
    tr = get(cfg, "dev", "train")
    g = stream(0, "classical-sample")
    pick = g.choice(len(tr.x), 4000, replace=False)
    tr = tr.take(pick)
    tr = tr.take(tr.kind != KINDS.index("mask"))
    classical = linear.fit(measures.batch(measures.pad_features, tr.x), (tr.kind != 0).astype(float), l2=1.0)
    known = calib.kind != KINDS.index("mask")
    cnn, feats, hand = pad_inputs(q["pad"], calib.x)
    logit = np.log(np.clip(cnn, 1e-6, 1 - 1e-6) / np.clip(1 - cnn, 1e-6, 1))
    fit_a = a & known
    hybrid = linear.fit(np.column_stack([hand, logit])[fit_a], (calib.kind[fit_a] != 0).astype(float), l2=1.0)
    models = {"classical": classical, "hybrid": hybrid}
    live_b = b & (calib.kind == 0)
    pad_thr = {
        d: metrics.threshold_at_bpcer(pad_score(d, models, cnn, hand)[live_b], pol["pad"]["bpcer"]) for d in PAD_DESIGNS
    }
    # novelty reference: live and known-attack presentations in half A
    nfeat = novelty_inputs(feats, hand)
    ref = nfeat[fit_a]
    mu = ref.mean(0)
    cov = np.cov(ref.T) + np.eye(ref.shape[1]) * 1e-3
    icov = np.linalg.inv(cov)
    nov = np.einsum("ij,jk,ik->i", nfeat[b & known] - mu, icov, nfeat[b & known] - mu)
    novelty_thr = float(np.quantile(nov, pol["monitoring"]["novelty_quantile"]))
    # matcher thresholds and quality gate per embedder
    live = calib.take(calib.kind == 0)
    la, lb = halves(live)
    qual = measures.batch(measures.quality, live.x)
    matchers = {}
    for name in embedders:
        emb = train.embed(q[name], live.x)
        p = metrics.pairs(emb, live)
        thr = metrics.threshold_at_fmr(p.impostor_flat(), pol["operating_point"]["fmr"])
        thr_strict = metrics.threshold_at_fmr(p.impostor_flat(), pol["operating_point"]["fmr_strict"])
        selfie = live.device != DEVICES.index("enrol")
        qa = qual[selfie][la[selfie]]
        fail_a = (p.genuine[la[selfie]] < thr).astype(float)
        gate = linear.fit(qa, fail_a, l2=3.0)
        risk_b = gate.prob(qual[selfie][lb[selfie]])
        gate_thr = float(np.quantile(risk_b, 1 - pol["quality"]["retake_budget"]))
        matchers[name] = {
            "threshold": thr,
            "threshold_strict": thr_strict,
            "quality_gate": gate.to_dict(),
            "quality_threshold": gate_thr,
        }
        log(f"  calibrated {name}: threshold {thr:.3f} at FMR {pol['operating_point']['fmr']}")
    # the duplicate check's impostor tail: enrolment-to-enrolment pairs among dev gallery entries
    from fap.world.dataset import gallery

    gal, _, _ = gallery(cfg, "dev")
    g_emb = train.embed(q["arcface"], gal.x[:4000])
    sims = g_emb @ g_emb.T
    tail = fit_tail(sims[np.triu_indices(len(g_emb), 1)], top=1e-3)
    out = {
        "dedup_tail": {"a": tail.a, "b": tail.b, "c": tail.c, "t_min": tail.t_min},
        "pad": {
            "classical": classical.to_dict(),
            "hybrid": hybrid.to_dict(),
            "thresholds": pad_thr,
            "novelty": {"mean": mu.tolist(), "icov": icov.tolist(), "threshold": novelty_thr},
        },
        "matchers": matchers,
    }
    (cfg.root / "models" / "operating_points.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def load(cfg: Config) -> dict[str, Any]:
    ops = json.loads((cfg.root / "models" / "operating_points.json").read_text())
    ops["pad"]["models"] = {
        "classical": linear.Logistic.from_dict(ops["pad"]["classical"]),
        "hybrid": linear.Logistic.from_dict(ops["pad"]["hybrid"]),
    }
    return ops
