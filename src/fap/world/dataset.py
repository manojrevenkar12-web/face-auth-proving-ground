"""Datasets rendered from the synthetic world, cached as .npz under data/ (not committed; rebuilt on demand).

Identity ranges never overlap between parts: the models never see a calibration or test identity in training.
Held-out worlds use a different seed, so their identities, captures and attacks are all new.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fap.config import Config
from fap.rng import stream
from fap.world import faces

KINDS = ("live", "print", "replay", "mask")
DEVICES = ("enrol", "high", "mid", "low")


@dataclass
class Images:
    x: np.ndarray  # uint8 [n, h, w, 3] BGR
    uid: np.ndarray  # identity
    tone: np.ndarray  # skin-tone cohort
    device: np.ndarray  # index into DEVICES
    kind: np.ndarray  # index into KINDS
    low_light: np.ndarray
    occluded: np.ndarray
    yaw: np.ndarray

    def take(self, m: np.ndarray) -> Images:
        return Images(*(getattr(self, f)[m] for f in self.__dataclass_fields__))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f: getattr(self, f) for f in self.__dataclass_fields__})

    @classmethod
    def load(cls, path: Path) -> Images:
        z = np.load(path)
        return cls(*(z[f] for f in cls.__dataclass_fields__))

    @classmethod
    def concat(cls, parts: list[Images]) -> Images:
        return cls(*(np.concatenate([getattr(p, f) for p in parts]) for f in cls.__dataclass_fields__))


def uid_range(cfg: Config, split: str, part: str) -> range:
    ids = cfg.world["splits"][split]["identities"]
    start = 0
    for name in ("train", "calib", "test"):
        if name not in ids:
            continue
        if name == part:
            return range(start, start + ids[name])
        start += ids[name]
    raise KeyError(f"{split} has no {part} part")


def _row(rows: list[tuple], img: np.ndarray, who: faces.Identity, c: faces.Capture, kind: str) -> None:
    rows.append(
        (
            img,
            who.uid,
            who.tone,
            DEVICES.index(c.device),
            KINDS.index(kind),
            c.low_light,
            c.glasses or c.lower_mask or c.hand,
            c.yaw,
        )
    )


def _pack(rows: list[tuple]) -> Images:
    cols = list(zip(*rows, strict=True))
    return Images(np.stack(cols[0]), *(np.array(c) for c in cols[1:]))


def render(
    cfg: Config,
    split: str,
    part: str,
    attacks: tuple[str, ...],
    per_identity: int,
    shift: dict[str, Any] | None = None,
    device_override: str | None = None,
    limit: int | None = None,
) -> Images:
    """For each identity: one enrolment capture, `per_identity` phone captures, one of each attack kind."""
    w = cfg.world
    seed = w["splits"][split]["seed"]
    rows: list[tuple] = []
    for uid in list(uid_range(cfg, split, part))[:limit]:
        who = faces.identity(w, seed, uid)
        g = stream(seed, f"captures:{part}:{uid}")
        c = faces.capture_conditions(w, g, "enrol")
        _row(rows, faces.live(w, who, c, g), who, c, "live")
        for _ in range(per_identity):
            c = faces.capture_conditions(w, g, device_override or faces.device_for(w, g), shift)
            _row(rows, faces.live(w, who, c, g), who, c, "live")
        for kind in attacks:
            c = faces.capture_conditions(w, g, device_override or faces.device_for(w, g), shift)
            _row(rows, faces.attack(w, kind, who, c, g, shift), who, c, kind)
    return _pack(rows)


def get(cfg: Config, split: str, part: str) -> Images:
    """Cached dataset for a split/part. Training gets print and replay; evaluation also gets the unseen mask."""
    path = cfg.root / "data" / f"{split}_{part}.npz"
    if path.exists():
        return Images.load(path)
    shift = cfg.world["heldout_shift"] if split == "heldout" else None
    if part == "train":
        ds = Images.concat(
            [
                render(cfg, split, part, ("print", "replay"), cfg.world["captures"]["train_per_identity"], shift),
                render_extra_attacks(cfg, split, part),
            ]
        )
    else:
        ds = render(cfg, split, part, ("print", "replay", "mask"), cfg.world["captures"]["eval_selfies"], shift)
    ds.save(path)
    return ds


def render_extra_attacks(cfg: Config, split: str, part: str) -> Images:
    """A second print and replay per training identity, so attacks are a third of the PAD training data."""
    w = cfg.world
    seed = w["splits"][split]["seed"]
    rows: list[tuple] = []
    for uid in uid_range(cfg, split, part):
        who = faces.identity(w, seed, uid)
        g = stream(seed, f"extra-attacks:{uid}")
        for kind in ("print", "replay", "print", "replay"):
            c = faces.capture_conditions(w, g, faces.device_for(w, g))
            _row(rows, faces.attack(w, kind, who, c, g), who, c, kind)
    return _pack(rows)


GALLERY_START = 100_000  # identity numbers for the large duplicate-check gallery, far from every other part


def gallery(cfg: Config, split: str) -> tuple[Images, Images, Images]:
    """Enrolment captures for the duplicate check: the enrolled set, genuinely new people, and returning people.

    Returning people are second enrolment captures (new session, same person) of the first gallery entries.
    """
    path = cfg.root / "data" / f"{split}_gallery.npz"
    lab = cfg.lab["gallery"]
    n, k_new, k_dup = lab["size"], lab["newcomers"], lab["duplicates"]
    if path.exists():
        ds = Images.load(path)
    else:
        w = cfg.world
        seed = w["splits"][split]["seed"]
        rows: list[tuple] = []
        for i in range(n + k_new):
            uid = GALLERY_START + i
            who = faces.identity(w, seed, uid)
            g = stream(seed, f"gallery:{uid}")
            c = faces.capture_conditions(w, g, "enrol")
            _row(rows, faces.live(w, who, c, g), who, c, "live")
        stride = max(1, n // k_dup)
        for j in range(k_dup):
            uid = GALLERY_START + j * stride
            who = faces.identity(w, seed, uid)
            g = stream(seed, f"gallery-return:{uid}")
            c = faces.capture_conditions(w, g, "enrol")
            _row(rows, faces.live(w, who, c, g), who, c, "live")
        ds = _pack(rows)
        ds.save(path)
    return ds.take(np.arange(n)), ds.take(np.arange(n, n + k_new)), ds.take(np.arange(n + k_new, n + k_new + k_dup))
