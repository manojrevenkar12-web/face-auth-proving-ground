"""Red-team sweep: where does presentation-attack detection stop working as the attacker improves?

The attacker controls the medium: a screen with weaker moire (a better display), with or without glare; paper
with a wider dynamic range and finer halftone (a better printer). For each setting, attacks are rendered
against test identities and the share accepted as live (APCER) is measured at the frozen dev threshold.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch

from fap.config import Config
from fap.evaluation import calibrate
from fap.rng import stream
from fap.world import faces
from fap.world.dataset import uid_range

REPLAY_AMPLITUDE = (0.0, 0.015, 0.03, 0.05, 0.08, 0.12)
PRINT_RANGE = (0.62, 0.72, 0.82, 0.92)
PRINT_PERIOD = (2.5, 3.5, 5.0)


def _render(cfg: Config, world: dict[str, Any], kind: str, split: str, n: int, tag: str) -> np.ndarray:
    seed = world["splits"][split]["seed"]
    ids = list(uid_range(cfg, split, "test"))[:n]
    out = []
    for u in ids:
        g = stream(seed, f"redteam:{tag}:{u}")
        who = faces.identity(world, seed, u)
        out.append(faces.attack(world, kind, who, faces.capture_conditions(world, g, "mid"), g))
    return np.stack(out)


def sweep(cfg: Config, split: str, pad_model: torch.nn.Module, ops: dict[str, Any], n: int = 150) -> dict[str, Any]:
    thr = ops["pad"]["thresholds"]
    models = ops["pad"]["models"]

    def apcer(x: np.ndarray) -> dict[str, float]:
        cnn, _, hand = calibrate.pad_inputs(pad_model, x)
        return {
            k: round(float(np.mean(calibrate.pad_score(k, models, cnn, hand) < thr[k])), 4) for k in ("cnn", "hybrid")
        }

    replay = []
    for glare in (0.0, 1.0):
        for amp in REPLAY_AMPLITUDE:
            w = copy.deepcopy(cfg.world)
            w["attacks"]["replay"].update(moire_amplitude=[amp, amp], glare=glare)
            replay.append(
                {"amplitude": amp, "glare": glare, **apcer(_render(cfg, w, "replay", split, n, f"r{amp}{glare}"))}
            )
    prints = []
    for rng_ in PRINT_RANGE:
        for period in PRINT_PERIOD:
            w = copy.deepcopy(cfg.world)
            w["attacks"]["print"].update(dynamic_range=[rng_, rng_], halftone_period=[period, period])
            prints.append(
                {
                    "dynamic_range": rng_,
                    "period": period,
                    **apcer(_render(cfg, w, "print", split, n, f"p{rng_}{period}")),
                }
            )

    # what the sweep predicts for replays whose moire amplitude is drawn from a given range (half with glare)
    def predict(lo: float, hi: float) -> float:
        amps = np.linspace(lo, hi, 41)
        p_glare = cfg.world["attacks"]["replay"]["glare"]
        mean = {
            gl: float(
                np.interp(
                    amps,
                    [x["amplitude"] for x in replay if x["glare"] == gl],
                    [x["hybrid"] for x in replay if x["glare"] == gl],
                ).mean()
            )
            for gl in (0.0, 1.0)
        }
        return (1 - p_glare) * mean[0.0] + p_glare * mean[1.0]

    shifted = cfg.world["heldout_shift"]["replay_moire_amplitude"]
    return {
        "replay": replay,
        "print": prints,
        "attacks_per_cell": n,
        "predicted_replay_apcer_trained_range": round(predict(*cfg.world["attacks"]["replay"]["moire_amplitude"]), 4),
        "predicted_replay_apcer_heldout_screens": round(predict(*shifted), 4),
        "trained_replay_amplitude": cfg.world["attacks"]["replay"]["moire_amplitude"],
        "trained_print_range": cfg.world["attacks"]["print"]["dynamic_range"],
    }
