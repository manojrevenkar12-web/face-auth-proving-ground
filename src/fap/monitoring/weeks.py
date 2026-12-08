"""Twelve weeks of production traffic, and the label-free monitors that should notice when it changes.

Users authenticate against their enrolment; a few attackers replay a victim's photo on a screen. Two things
happen that nobody announces: a new phone model with heavy noise reduction and a colour cast reaches part of
the user base, and a wave of mask attacks (never seen in training) starts. Production has no labels. It sees
device model, quality risk, PAD score, PAD-feature novelty and match score, and must notice from those.

Monitors compared:
- aggregate: weekly reject rate over all traffic against the baseline weeks
- sliced: weekly reject rate per device model against its own baseline (new models: the pooled baseline)
- pad_rejects: weekly share of presentations PAD rejects
- novelty: weekly share of presentations whose PAD features are far from anything seen in calibration, per known
  device model against its own baseline (a brand-new device is unfamiliar by definition, so it is left to the
  device monitors and does not mask or fake an attack signal)
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import torch

from fap.config import Config
from fap.evaluation import calibrate
from fap.models import linear, train
from fap.quality import measures
from fap.rng import stream
from fap.world import faces
from fap.world.dataset import uid_range


def simulate(cfg: Config, split: str, models: dict[str, torch.nn.Module], ops: dict[str, Any]) -> dict[str, Any]:
    w, lab, pol = cfg.world, cfg.lab, cfg.policy
    seed = w["splits"][split]["seed"]
    inc = lab["incidents"][split]
    phone, mask_week = inc["new_phone"], inc["mask_wave"]["week"]
    ids = list(uid_range(cfg, split, "test"))
    people = {u: faces.identity(w, seed, u) for u in ids}
    shift = w["heldout_shift"] if split == "heldout" else None
    # enrolments: the same captures the test set uses would be fine; render fresh ones for independence
    enrol = {}
    for u in ids:
        g = stream(seed, f"monitor-enrol:{u}")
        enrol[u] = faces.live(w, people[u], faces.capture_conditions(w, g, "enrol"), g)
    e_emb = dict(zip(ids, train.embed(models["arcface"], np.stack([enrol[u] for u in ids])), strict=True))
    m = ops["matchers"]["arcface"]
    gate = linear.Logistic.from_dict(m["quality_gate"])
    nov = ops["pad"]["novelty"]
    mu, icov = np.array(nov["mean"]), np.array(nov["icov"])
    pthr = ops["pad"]["thresholds"]["hybrid"]
    weeks = []
    for week in range(1, lab["weeks"] + 1):
        g = stream(seed, f"week:{week}")
        imgs, device, kind, victim = [], [], [], []
        for _ in range(lab["traffic"]["users_per_week"]):
            u = int(g.choice(ids))
            dev = faces.device_for(w, g)
            c = faces.capture_conditions(w, g, dev, shift)
            label = dev
            share = min(phone["cap"], phone["ramp"] * (week - phone["week"] + 1)) if week >= phone["week"] else 0.0
            if g.random() < share:
                c = replace(c, blur=g.uniform(*phone["blur"]), noise=phone["noise"], colour_temp=phone["colour_temp"])
                label = "new_phone"
            imgs.append(faces.live(w, people[u], c, g))
            device.append(label)
            kind.append("live")
            victim.append(u)
        n_att = int(lab["traffic"]["users_per_week"] * lab["traffic"]["replay_share"])
        if week >= mask_week:
            n_att += int(lab["traffic"]["users_per_week"] * lab["traffic"]["mask_share"])
        for j in range(n_att):
            u = int(g.choice(ids))
            k = "replay" if j < int(lab["traffic"]["users_per_week"] * lab["traffic"]["replay_share"]) else "mask"
            dev = faces.device_for(w, g)
            imgs.append(faces.attack(w, k, people[u], faces.capture_conditions(w, g, dev, shift), g, shift))
            device.append(dev)
            kind.append(k)
            victim.append(u)
        x = np.stack(imgs)
        emb = train.embed(models["arcface"], x)
        cnn, feats, hand = calibrate.pad_inputs(models["pad"], x)
        pad = calibrate.pad_score("hybrid", ops["pad"]["models"], cnn, hand)
        nf = calibrate.novelty_inputs(feats, hand)
        dist = np.einsum("ij,jk,ik->i", nf - mu, icov, nf - mu)
        risk = gate.prob(measures.batch(measures.quality, x))
        match = np.array([e @ e_emb[v] for e, v in zip(emb, victim, strict=True)])
        reject = (pad >= pthr) | (match < m["threshold"]) | (risk > m["quality_threshold"])
        dev_arr, kind_arr = np.array(device), np.array(kind)
        weeks.append(
            {
                "week": week,
                "n": len(x),
                "reject_rate": float(reject.mean()),
                "reject_by_device": {
                    d: [int(reject[dev_arr == d].sum()), int((dev_arr == d).sum())] for d in sorted(set(device))
                },
                "pad_reject_rate": float((pad >= pthr).mean()),
                "novelty_rate": float((dist > nov["threshold"]).mean()),
                "novelty_by_device": {
                    d: [int((dist > nov["threshold"])[dev_arr == d].sum()), int((dev_arr == d).sum())]
                    for d in sorted(set(device))
                },
                # truth, for scoring the monitors only
                "true_live_frr_new_phone": float(reject[(dev_arr == "new_phone") & (kind_arr == "live")].mean())
                if np.any(dev_arr == "new_phone")
                else None,
                "true_mask_accept": float(((pad < pthr) & (match >= m["threshold"]))[kind_arr == "mask"].mean())
                if np.any(kind_arr == "mask")
                else None,
            }
        )
    return score(weeks, phone["week"], mask_week, pol["monitoring"])


def _alarm(rate: float, n: int, base: float, sd: float, sigma: float) -> bool:
    binom = np.sqrt(max(base * (1 - base), 1e-6) / max(n, 1))
    return rate > base + sigma * max(sd, binom)


def score(weeks: list[dict[str, Any]], phone_week: int, mask_week: int, mon: dict[str, Any]) -> dict[str, Any]:
    b = weeks[: mon["baseline_weeks"]]
    sigma = mon["sigma"]
    out: dict[str, Any] = {"weeks": weeks}
    alarms: dict[str, list[int]] = {"aggregate": [], "sliced": [], "pad_rejects": [], "novelty": []}
    for key, field in (("aggregate", "reject_rate"), ("pad_rejects", "pad_reject_rate")):
        vals = np.array([x[field] for x in b])
        for x in weeks[mon["baseline_weeks"] :]:
            if _alarm(x[field], x["n"], float(vals.mean()), float(vals.std(ddof=1)), sigma):
                alarms[key].append(x["week"])
    known: dict[str, list[int]] = {}
    for x in b:
        for d, (k, n) in x["novelty_by_device"].items():
            acc = known.setdefault(d, [0, 0])
            acc[0] += k
            acc[1] += n
    for x in weeks[mon["baseline_weeks"] :]:
        for d, (k, n) in x["novelty_by_device"].items():
            if d in known and n >= 30 and _alarm(k / n, n, known[d][0] / known[d][1], 0.0, sigma):
                alarms["novelty"].append(x["week"])
                break
    # each known device against its own baseline; a device model never seen before against the pooled baseline
    base_dev: dict[str, list[int]] = {}
    for x in b:
        for d, (r, n) in x["reject_by_device"].items():
            acc = base_dev.setdefault(d, [0, 0])
            acc[0] += r
            acc[1] += n
    pooled = sum(r for r, _ in base_dev.values()) / sum(n for _, n in base_dev.values())
    for x in weeks[mon["baseline_weeks"] :]:
        for d, (r, n) in x["reject_by_device"].items():
            base = base_dev[d][0] / base_dev[d][1] if d in base_dev else pooled
            if n >= 30 and _alarm(r / n, n, base, 0.0, sigma):
                alarms["sliced"].append(x["week"])
                break
    out["alarms"] = alarms

    def first_after(ws: list[int], start: int) -> int | None:
        after = [w for w in ws if w >= start]
        return after[0] - start if after else None

    out["detect"] = {
        "new_phone": {k: first_after(alarms[k], phone_week) for k in ("aggregate", "sliced")},
        "mask_wave": {k: first_after(alarms[k], mask_week) for k in ("pad_rejects", "novelty")},
    }
    out["false_alarms_before_incidents"] = {
        k: sum(1 for w in v if w < min(phone_week, mask_week)) for k, v in alarms.items()
    }
    return out
