"""A whole split: evaluation, duplicate check, monitoring weeks and the red-team sweep, written to results/."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fap.config import Config
from fap.dedup.scale import Tail
from fap.evaluation import redteam
from fap.lab import dedup_eval, evaluate
from fap.monitoring import weeks

# measured on whatever machine runs the study: reported, excluded from the hash and from every claim
MACHINE_FIELDS = ("fp32_ms", "int8_ms", "rust_comparisons_per_s", "numpy_comparisons_per_s", "mpc_comparisons_per_s")


def run(cfg: Config, split: str, log=print) -> dict[str, Any]:
    torch.set_num_threads(1)
    out = evaluate.evaluate(cfg, split, log)
    shared = out.pop("_shared")
    q, ops = shared["q"], shared["ops"]
    log(f"  {split}: duplicate check")
    out["dedup"] = dedup_eval.report(cfg, split, q["arcface"], ops["matchers"]["arcface"], Tail(**ops["dedup_tail"]))
    log(f"  {split}: monitoring weeks")
    out["monitoring"] = weeks.simulate(cfg, split, q, ops)
    log(f"  {split}: red-team sweep")
    out["redteam"] = redteam.sweep(cfg, split, q["pad"], ops)
    out["derived"] = derive(out, cfg)
    out["result_hash"] = result_hash(out)
    return out


def derive(r: dict[str, Any], cfg: Config) -> dict[str, float]:
    m = r["matchers"]["arcface"]
    c = m["cohort_fnmr"]
    low = np.mean([c[f"tone{t}_low"] for t in range(3)])
    high = np.mean([c[f"tone{t}_high"] for t in range(3)])
    sk = r["matchers"]["skewed"]["cohort_fmr"]
    det = r["monitoring"]["detect"]["new_phone"]
    horizon = cfg.lab["weeks"] + 1
    agg = det["aggregate"] if det["aggregate"] is not None else horizon
    sl = det["sliced"] if det["sliced"] is not None else horizon
    return {
        "quality_gate_frr_cut": round(
            r["system"]["without_quality_gate"]["frr"] - r["system"]["with_quality_gate"]["frr"], 5
        ),
        "int8_fnmr_delta": round(
            r["quantization"]["embedder"]["int8_fnmr"] - r["quantization"]["embedder"]["fp32_fnmr"], 5
        ),
        "low_to_high_phone_fnmr": round(float(low / max(high, 1e-9)), 3),
        "hybrid_print_gain_over_cnn": round(r["pad"]["cnn"]["apcer_print"] - r["pad"]["hybrid"]["apcer_print"], 5),
        "skewed_tone_fmr_ratio": round(max(sk[t] / max(m["cohort_fmr"][t], 1e-9) for t in sk), 3),
        "binary_minus_float_fnir": round(r["dedup"]["binary"]["binary_fnir"] - r["dedup"]["binary"]["float_fnir"], 5),
        "phone_sliced_lead_weeks": agg - sl,
        "false_alarms": sum(r["monitoring"]["false_alarms_before_incidents"].values()),
    }


def _strip(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in MACHINE_FIELDS}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    if isinstance(x, float):
        return round(x, 4)
    return x


def result_hash(out: dict[str, Any]) -> str:
    body = {k: v for k, v in out.items() if k != "result_hash"}
    return hashlib.sha256(json.dumps(_strip(body), sort_keys=True, default=_json).encode()).hexdigest()[:16]


def _json(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def write(root: Path, split: str, out: dict[str, Any]) -> str:
    p = Path(root) / "results" / f"{split}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, sort_keys=True, default=_json) + "\n")
    return out["result_hash"]
