"""One split's evaluation: matcher, PAD, the full authentication flow, releases, quantization and duplicates.

All models, fitted helpers and thresholds come from dev (models/). This module only measures.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from fap.config import Config
from fap.evaluation import calibrate, metrics
from fap.models import linear, quantize, train
from fap.quality import measures
from fap.world.dataset import DEVICES, KINDS, Images, get

INCUMBENT = "arcface"
CANDIDATES = ("softmax", "arcface_m07", "wide", "skewed", "distilled")


def _r(x: float, d: int = 5) -> float:
    return round(float(x), d)


def matcher_report(
    cfg: Config, name: str, model: torch.nn.Module, live: Images, ops: dict[str, Any], seed: int
) -> tuple[dict[str, Any], metrics.Pairs]:
    m = ops["matchers"][name]
    p = metrics.pairs(train.embed(model, live.x), live)
    thr = m["threshold"]
    lo, hi = metrics.bootstrap_fnmr(p, thr, seed, cfg.lab["bootstrap"])
    cohorts = metrics.cohort_fnmr(p, thr)
    worst = max(cohorts, key=lambda k: cohorts[k])
    return {
        "threshold": _r(thr),
        "fnmr": _r(metrics.fnmr(p.genuine, thr)),
        "fnmr_ci": [_r(lo), _r(hi)],
        "fmr": _r(metrics.fmr(p.impostor_flat(), thr), 6),
        "fnmr_strict": _r(metrics.fnmr(p.genuine, m["threshold_strict"])),
        "fmr_strict": _r(metrics.fmr(p.impostor_flat(), m["threshold_strict"]), 6),
        "cohort_fnmr": {k: _r(v) for k, v in cohorts.items()},
        "worst_cohort": worst,
        "worst_cohort_fnmr": _r(cohorts[worst]),
        "cohort_fmr": {k: _r(v, 6) for k, v in metrics.cohort_fmr(p, thr).items()},
        "low_light_fnmr": _r(metrics.fnmr(p.genuine[p.selfie_low_light], thr)),
        "det": [(_r(f, 6), _r(r)) for f, r in metrics.det(p)],
    }, p


def system_report(
    cfg: Config,
    ds: Images,
    emb: np.ndarray,
    pad: np.ndarray,
    pad_thr: float,
    qual: np.ndarray,
    ops_m: dict[str, Any],
    use_gate: bool,
) -> dict[str, Any]:
    """The whole Face Auth flow per transaction: capture -> quality gate (retake) -> PAD -> match."""
    gate = linear.Logistic.from_dict(ops_m["quality_gate"])
    risk = gate.prob(qual)
    thr = ops_m["threshold"]
    enrol = (ds.device == DEVICES.index("enrol")) & (ds.kind == 0)
    e_idx = {int(u): int(i) for u, i in zip(ds.uid[enrol], np.flatnonzero(enrol), strict=True)}
    selfies: dict[int, list[int]] = {}
    for i in np.flatnonzero((ds.device != DEVICES.index("enrol")) & (ds.kind == 0)):
        selfies.setdefault(int(ds.uid[i]), []).append(int(i))
    max_retakes = cfg.policy["quality"]["max_retakes"]
    rejects = attempts = tx = 0
    by_tone = np.zeros((3, 2))
    for uid, idx in selfies.items():
        e = emb[e_idx[uid]]
        for start in range(len(idx)):
            seq = [idx[(start + j) % len(idx)] for j in range(max_retakes + 1)]
            used = seq[-1]
            n_att = len(seq)
            if use_gate:
                for j, i in enumerate(seq):
                    if risk[i] <= ops_m["quality_threshold"]:
                        used, n_att = i, j + 1
                        break
            else:
                used, n_att = seq[0], 1
            fail = pad[used] >= pad_thr or float(emb[used] @ e) < thr
            rejects += fail
            attempts += n_att
            tx += 1
            by_tone[ds.tone[used]] += [fail, 1]
    out = {
        "frr": _r(rejects / tx),
        "captures_per_transaction": _r(attempts / tx, 3),
        "frr_by_tone": [_r(a / b) for a, b in by_tone],
    }
    # attacks against their victim's enrolment: accepted if PAD passes and the face matches
    for k, name in enumerate(KINDS):
        if k == 0:
            continue
        ia = np.flatnonzero(ds.kind == k)
        sims = np.array([emb[i] @ emb[e_idx[int(ds.uid[i])]] for i in ia])
        matched = sims >= thr
        out[f"attack_match_{name}"] = _r(np.mean(matched))
        out[f"attack_accept_{name}"] = _r(np.mean(matched & (pad[ia] < pad_thr)))
    return out


def evaluate(cfg: Config, split: str, log=print) -> dict[str, Any]:
    torch.set_num_threads(1)
    seed = cfg.world["splits"][split]["seed"]
    ops = calibrate.load(cfg)
    names = [INCUMBENT, *CANDIDATES]
    q = calibrate.int8_models(cfg, names)
    ds = get(cfg, split, "test")
    live = ds.take(ds.kind == 0)
    out: dict[str, Any] = {"split": split, "test_identities": len(np.unique(ds.uid))}

    # matchers, int8 as shipped
    reports, pairs = {}, {}
    for n in names:
        reports[n], pairs[n] = matcher_report(cfg, n, q[n], live, ops, seed)
        log(f"  {split} {n}: FNMR {reports[n]['fnmr']:.4f} at FMR {reports[n]['fmr']:.5f}")
    out["matchers"] = reports

    # quantization: fp32 vs int8 for the incumbent and the PAD network
    fp = train.load_embedder(cfg, INCUMBENT)
    fp_rep, _ = matcher_report(cfg, INCUMBENT, fp, live, ops, seed)
    pad_fp = train.load_pad(cfg)
    size = cfg.world["image_size"]
    out["quantization"] = {
        "embedder": {
            "fp32_fnmr": fp_rep["fnmr"],
            "int8_fnmr": reports[INCUMBENT]["fnmr"],
            "fp32_bytes": quantize.weight_bytes(fp),
            "int8_bytes": quantize.weight_bytes(q[INCUMBENT]),
            "fp32_ms": _r(quantize.latency_ms(fp, size), 3),
            "int8_ms": _r(quantize.latency_ms(q[INCUMBENT], size), 3),
        },
        "pad": {
            "fp32_bytes": quantize.weight_bytes(pad_fp),
            "int8_bytes": quantize.weight_bytes(q["pad"]),
            "fp32_ms": _r(quantize.latency_ms(pad_fp, size), 3),
            "int8_ms": _r(quantize.latency_ms(q["pad"], size), 3),
        },
    }

    # PAD designs on every presentation, the unseen mask included
    cnn, feats, hand = calibrate.pad_inputs(q["pad"], ds.x)
    pad_out = {}
    for d in calibrate.PAD_DESIGNS:
        s = calibrate.pad_score(d, ops["pad"]["models"], cnn, hand)
        pad_out[d] = {k: _r(v) for k, v in metrics.pad_rates(s, ds.kind, ops["pad"]["thresholds"][d]).items()}
    out["pad"] = pad_out

    # the full flow with the incumbent, hybrid PAD, with and without the quality gate
    emb_all = train.embed(q[INCUMBENT], ds.x)
    hybrid = calibrate.pad_score("hybrid", ops["pad"]["models"], cnn, hand)
    qual = measures.batch(measures.quality, ds.x)
    m = ops["matchers"][INCUMBENT]
    pthr = ops["pad"]["thresholds"]["hybrid"]
    out["system"] = {
        "with_quality_gate": system_report(cfg, ds, emb_all, hybrid, pthr, qual, m, True),
        "without_quality_gate": system_report(cfg, ds, emb_all, hybrid, pthr, qual, m, False),
        "without_pad": system_report(cfg, ds, emb_all, np.zeros(len(ds.x)), 1.0, qual, m, True),
    }

    # releases: each candidate against production, on the same selfies
    pol = cfg.policy
    inc = reports[INCUMBENT]
    rel = {}
    for n in CANDIDATES:
        c = reports[n]
        card = train.load_card(cfg, n)
        diff = metrics.paired_diff(
            pairs[INCUMBENT], pairs[n], inc["threshold"], c["threshold"], seed, cfg.lab["bootstrap"]
        )
        pad_card = train.load_card(cfg, "pad")
        cohort_diffs = {}
        for t, dv in metrics.COHORTS:
            cm = (pairs[n].selfie_tone == t) & (pairs[n].selfie_device == dv)
            cd = metrics.paired_diff(
                pairs[INCUMBENT],
                pairs[n],
                inc["threshold"],
                c["threshold"],
                seed,
                cfg.lab["bootstrap"],
                mask=cm,
                level=pol["release"]["cohort_confidence"],
            )
            cohort_diffs[f"tone{t}_{DEVICES[dv]}"] = {k: _r(v) for k, v in cd.items()}
        ll = pairs[n].selfie_low_light
        cd = metrics.paired_diff(
            pairs[INCUMBENT],
            pairs[n],
            inc["threshold"],
            c["threshold"],
            seed,
            cfg.lab["bootstrap"],
            mask=ll,
            level=pol["release"]["cohort_confidence"],
        )
        cohort_diffs["low_light"] = {k: _r(v) for k, v in cd.items()}
        regressed = [k for k, v in cohort_diffs.items() if v["lo"] > 0]
        checks = {
            "budget_macs": card["macs"] + pad_card["macs"] <= pol["budget"]["macs"],
            "budget_bytes": quantize.weight_bytes(q[n]) + quantize.weight_bytes(q["pad"])
            <= pol["budget"]["weight_bytes"],
            "aggregate_noninferior": diff["hi"] <= pol["release"]["aggregate_noninferiority"],
            "no_cohort_regression": not regressed,
            "cohort_fmr": all(
                c["cohort_fmr"][t] <= pol["release"]["cohort_fmr_factor"] * max(inc["cohort_fmr"][t], 1e-6)
                for t in c["cohort_fmr"]
            ),
        }
        rel[n] = {
            "fnmr": c["fnmr"],
            "diff": {k: _r(v) for k, v in diff.items()},
            "worst_cohort": c["worst_cohort"],
            "worst_cohort_fnmr": c["worst_cohort_fnmr"],
            "macs": card["macs"],
            "cohort_diffs": cohort_diffs,
            "regressed_cohorts": regressed,
            "int8_bytes": quantize.weight_bytes(q[n]),
            "checks": checks,
            "passes": all(checks.values()),
            "better_on_aggregate": c["fnmr"] < inc["fnmr"],
        }
    out["releases"] = rel
    better = [n for n in CANDIDATES if rel[n]["better_on_aggregate"]]
    agg_pick = min(better, key=lambda n: rel[n]["fnmr"]) if better else INCUMBENT
    fits = [n for n in better if rel[n]["checks"]["budget_macs"] and rel[n]["checks"]["budget_bytes"]]
    budget_pick = min(fits, key=lambda n: rel[n]["fnmr"]) if fits else INCUMBENT
    passing = [n for n in CANDIDATES if rel[n]["passes"] and rel[n]["better_on_aggregate"]]
    gate_pick = min(passing, key=lambda n: rel[n]["fnmr"]) if passing else INCUMBENT
    out["release_process"] = {
        p: {
            "ships": pick,
            "fnmr": reports[pick]["fnmr"],
            "worst_cohort_fnmr": reports[pick]["worst_cohort_fnmr"],
            "worst_cohort": reports[pick]["worst_cohort"],
            "macs": train.load_card(cfg, pick)["macs"],
        }
        for p, pick in (("aggregate_only", agg_pick), ("aggregate_and_budget", budget_pick), ("full_gate", gate_pick))
    }
    out["_shared"] = {"q": q, "ops": ops, "feats": feats}
    return out
