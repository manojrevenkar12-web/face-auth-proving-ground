"""The duplicate check measured on a 20,000-person gallery and extrapolated beyond it."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from fap.config import Config
from fap.dedup import codes
from fap.dedup.scale import Tail, fpir_from_q, measured, per_comparison_for
from fap.models import train
from fap.privacy import mpc
from fap.rng import stream
from fap.world.dataset import gallery


def _r(x: float, d: int = 5) -> float:
    return round(float(x), d)


def embeddings(
    cfg: Config, split: str, model: torch.nn.Module
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gal, new, dup = gallery(cfg, split)
    lab = cfg.lab["gallery"]
    stride = max(1, lab["size"] // lab["duplicates"])
    owner = np.arange(lab["duplicates"]) * stride
    return train.embed(model, gal.x), train.embed(model, new.x), train.embed(model, dup.x), owner


def report(cfg: Config, split: str, model: torch.nn.Module, ops_m: dict[str, Any], tail: Tail) -> dict[str, Any]:
    pol = cfg.policy["dedup"]
    G, NEW, DUP, owner = embeddings(cfg, split, model)
    fixed = ops_m["threshold"]
    rows = []
    for n in pol["measured_sizes"]:
        keep = owner < n
        scaled = tail.threshold_for(per_comparison_for(pol["fpir_target"], n))
        f = measured(G, NEW, DUP[keep], owner[keep], n, fixed)
        s = measured(G, NEW, DUP[keep], owner[keep], n, scaled)
        rows.append(
            {
                "n": n,
                "fixed_fpir": _r(f["fpir"]),
                "fixed_fnir": _r(f["fnir"]),
                "scaled_threshold": _r(scaled, 4),
                "scaled_fpir": _r(s["fpir"]),
                "scaled_fnir": _r(s["fnir"]),
            }
        )
    own = (DUP * G[owner]).sum(1)
    extra = []
    for n in pol["extrapolated_sizes"]:
        t = tail.threshold_for(per_comparison_for(pol["fpir_target"], n))
        extra.append(
            {
                "n": n,
                "fixed_fpir": _r(fpir_from_q(tail.q(fixed), n)),
                "scaled_threshold": _r(t, 4),
                "reachable": t < 1.0,
                "scaled_fnir": _r(np.mean(own < t)) if t < 1.0 else 1.0,
            }
        )
    # binary codes against float embeddings, both at the threshold that gives the FPIR target on this gallery
    proj = codes.projection(G.shape[1], pol["code_bits"])
    cg, cn, cd = codes.pack(G, proj), codes.pack(NEW, proj), codes.pack(DUP, proj)
    new_float = (NEW @ G.T).max(1)
    t_float = float(np.quantile(new_float, 1 - pol["fpir_target"]))
    best_dup_float = np.maximum(own, (DUP @ G.T).max(1))
    d_new, _ = codes.nearest_numpy(cg, cn)
    d_dup, _ = codes.nearest_numpy(cg, cd)
    t_bits = float(np.quantile(d_new, pol["fpir_target"]))
    binary = {
        "float_fnir": _r(np.mean(best_dup_float < t_float)),
        "binary_fnir": _r(np.mean(d_dup > t_bits)),
        "bits": pol["code_bits"],
        "gallery": len(G),
    }
    # throughput: numpy vs the Rust kernel on the same codes (machine dependent: reported, not claimed)
    q = cn[:500]
    t0 = time.perf_counter()
    dn, _ = codes.nearest_numpy(cg, q)
    tn = time.perf_counter() - t0
    if codes.kernel_available():
        t0 = time.perf_counter()
        dr, _ = codes.nearest_rust(cg, q, threads=1)
        tr = time.perf_counter() - t0
        binary["rust_matches_numpy"] = bool(np.array_equal(dn, dr))
        binary["rust_comparisons_per_s"] = int(len(q) * len(cg) / tr)
    binary["numpy_comparisons_per_s"] = int(len(q) * len(cg) / tn)
    # secret-shared comparison agrees with plaintext
    g = stream(0, f"mpc:{split}")
    bits = np.unpackbits(cg[:256].view(np.uint8), axis=1, bitorder="little")
    qb = np.unpackbits(cn[:1].view(np.uint8), axis=1, bitorder="little")[0]
    t0 = time.perf_counter()
    shared = mpc.hamming(qb, bits, g)
    tm = time.perf_counter() - t0
    binary["mpc_matches_plaintext"] = bool(np.array_equal(shared, (bits != qb).sum(1)))
    binary["mpc_comparisons_per_s"] = int(len(bits) / tm)
    return {
        "measured": rows,
        "extrapolated": extra,
        "binary": binary,
        "fixed_threshold": _r(fixed, 4),
        "tail": {"a": _r(tail.a, 3), "b": _r(tail.b, 3), "c": _r(tail.c, 3), "t_min": _r(tail.t_min, 4)},
    }
