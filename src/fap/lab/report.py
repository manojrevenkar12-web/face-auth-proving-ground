"""README, charts and the sample sheet, generated from results/. Prose lives in docs/README.template.md."""

from __future__ import annotations

import json
from pathlib import Path
from string import Template
from typing import Any

import cv2
import numpy as np
import yaml

from fap import config
from fap.lab import svg
from fap.lab.claims import check
from fap.lab.evaluate import CANDIDATES, INCUMBENT
from fap.rng import stream
from fap.world import faces

NAMES = {
    "arcface": "ArcFace m=0.3 (production)",
    "softmax": "Normalised softmax (m=0)",
    "arcface_m07": "ArcFace m=0.7",
    "wide": "1.5x wider network",
    "skewed": "No low-light augmentation, half the darkest-tone people",
    "distilled": "Distilled from the wide network",
}
PROCESS = {
    "aggregate_only": "Ship the best aggregate FNMR",
    "aggregate_and_budget": "Best aggregate that fits the phone budget",
    "full_gate": "**Full gate** (budget, non-inferiority, every cohort, cohort FMR)",
}


TONES = {"tone0": "lightest tone", "tone1": "medium tone", "tone2": "darkest tone"}
TIERS = {"high": "high-end phone", "mid": "mid-range phone", "low": "low-end phone"}


def cohort_name(k: str) -> str:
    if k == "low_light":
        return "low light"
    tone, _, tier = k.partition("_")
    return f"{TONES.get(tone, tone)}, {TIERS.get(tier, tier)}" if tier else TONES.get(tone, tone)


def pct(x: float | None, d: int = 1) -> str:
    return "–" if x is None else f"{100 * x:.{d}f}%"


def rate(x: float) -> str:
    if x == 0:
        return "0"
    return f"{x:.1e}" if x < 0.001 else f"{100 * x:.2f}%"


def samples(cfg: config.Config, path: Path) -> None:
    """A sheet of synthetic faces: enrolment, three phone tiers, then print, replay and mask attacks."""
    w = cfg.world
    rows = []
    for uid in (3, 18, 41, 77):
        who = faces.identity(w, 7, uid)
        g = stream(7, f"sheet:{uid}")
        row = [faces.live(w, who, faces.capture_conditions(w, g, "enrol"), g)]
        row += [faces.live(w, who, faces.capture_conditions(w, g, d), g) for d in ("high", "mid", "low")]
        row += [faces.attack(w, k, who, faces.capture_conditions(w, g, "high"), g) for k in faces.ATTACKS]
        rows.append(np.hstack([np.pad(r, ((2, 2), (2, 2), (0, 0)), constant_values=255) for r in row]))
    sheet = cv2.resize(np.vstack(rows), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def charts(r: dict[str, Any], split: str, d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    m = r["matchers"]
    series = [
        (NAMES[n], [(f, v) for f, v in m[n]["det"] if f >= 1e-5], False)
        for n in (INCUMBENT, "distilled", "wide", "skewed", "softmax")
    ]
    (d / "det.svg").write_text(
        svg.lines(
            "Verification error trade-off (DET)",
            f"False non-match rate against false match rate, int8 models, {split} test identities.",
            series,
            True,
            0.4,
            "false match rate (impostor accepted)",
            lambda v: f"{100 * v:.0f}%",
            [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
            lambda v: f"{v:g}",
            [(1e-3, "operating point")],
        )
    )
    c = m[INCUMBENT]["cohort_fnmr"]
    groups = ["high-end", "mid-range", "low-end"]
    devs = ("high", "mid", "low")
    tone_names = ("lightest", "medium", "darkest")
    (d / "cohorts.svg").write_text(
        svg.bars(
            "Who gets rejected: FNMR by skin tone and phone",
            f"Production model at the frozen threshold, {split} test identities.",
            groups,
            [(f"{t} skin tone", [c[f"tone{i}_{dv}"] for dv in devs]) for i, t in enumerate(tone_names)],
            max(0.05, max(c.values()) * 1.15),
            lambda v: f"{100 * v:.0f}%",
        )
    )
    pad = r["pad"]
    kinds = ("print", "replay", "mask")
    (d / "pad.svg").write_text(
        svg.bars(
            "Attacks accepted as live (APCER)",
            f"At the threshold that rejects 2% of live users; the mask was never trained on. {split}.",
            [f"{k}" + (" (unseen)" if k == "mask" else "") for k in kinds],
            [(design, [pad[design][f"apcer_{k}"] for k in kinds]) for design in ("classical", "cnn", "hybrid")],
            1.0,
            lambda v: f"{100 * v:.0f}%",
        )
    )
    ded = r["dedup"]
    meas = ded["measured"]
    ext = [e for e in ded["extrapolated"] if e["reachable"]]
    (d / "dedup.svg").write_text(
        svg.lines(
            "Duplicate check as the enrolled population grows",
            f"Measured to 20,000 people, extrapolated beyond (dashed). {split}.",
            [
                ("false duplicate flags, 1:1 threshold reused", [(e["n"], e["fixed_fpir"]) for e in meas], False),
                ("false duplicate flags, scaled threshold", [(e["n"], e["scaled_fpir"]) for e in meas], False),
                ("missed returning people, scaled threshold", [(e["n"], e["scaled_fnir"]) for e in meas], False),
                (
                    "missed returning people, extrapolated",
                    [(meas[-1]["n"], meas[-1]["scaled_fnir"])] + [(e["n"], e["scaled_fnir"]) for e in ext],
                    True,
                ),
            ],
            True,
            1.0,
            "people enrolled",
            lambda v: f"{100 * v:.0f}%",
            [1e3, 1e4, 1e5, 1e6, 1e7, 1e8],
            lambda v: f"{v:,.0f}",
            [(min(e["n"] for e in ded["extrapolated"] if not e["reachable"]), "no threshold reaches 1% from here")]
            if any(not e["reachable"] for e in ded["extrapolated"])
            else None,
        )
    )
    mon = r["monitoring"]
    wk = mon["weeks"]

    def dev_rate(x: dict[str, Any], dv: str) -> float | None:
        v = x["reject_by_device"].get(dv)
        return v[0] / v[1] if v and v[1] else None

    def known_novelty(x: dict[str, Any]) -> float:
        k = [v for dv, v in x["novelty_by_device"].items() if dv != "new_phone"]
        return sum(a for a, _ in k) / max(1, sum(b for _, b in k))

    mseries: list[tuple[str, list[tuple[float, float | None]], bool]] = [
        ("all traffic, reject rate", [(x["week"], x["reject_rate"]) for x in wk], False),
        ("new phone model, reject rate", [(x["week"], dev_rate(x, "new_phone")) for x in wk], False),
        ("unfamiliar presentations, known phones", [(x["week"], known_novelty(x)) for x in wk], False),
        ("rejected as attacks", [(x["week"], x["pad_reject_rate"]) for x in wk], True),
    ]
    top = max(y for _, pts, _ in mseries for _, y in pts if y is not None)
    (d / "monitoring.svg").write_text(
        svg.lines(
            "Production weeks: what the monitors see",
            f"No labels: reject rates and the share of unfamiliar presentations. {split}.",
            mseries,
            False,
            float(np.ceil(top * 1.15 / 0.2) * 0.2),
            "week",
            lambda v: f"{100 * v:.0f}%",
            list(range(1, len(wk) + 1)),
            lambda v: f"{v:g}",
            r["_marks"],
        )
    )
    rt = r["redteam"]
    amps = sorted({x["amplitude"] for x in rt["replay"]})
    (d / "redteam_replay.svg").write_text(
        svg.heat(
            "Red team: screens with weaker moire",
            f"Share of replays accepted as live (hybrid PAD), {rt['attacks_per_cell']} per cell. {split}.",
            ["no glare", "with glare"],
            [f"moire {a:g}" for a in amps],
            [
                [next(x["hybrid"] for x in rt["replay"] if x["amplitude"] == a and x["glare"] == gl) for a in amps]
                for gl in (0.0, 1.0)
            ],
            lambda v: f"{100 * v:.0f}%",
        )
    )
    ranges = sorted({x["dynamic_range"] for x in rt["print"]})
    periods = sorted({x["period"] for x in rt["print"]})
    (d / "redteam_print.svg").write_text(
        svg.heat(
            "Red team: better printers",
            f"Share of prints accepted as live (hybrid PAD) by paper dynamic range and dot period. {split}.",
            [f"dots every {p:g} px" for p in periods],
            [f"range {g:g}" for g in ranges],
            [
                [next(x["hybrid"] for x in rt["print"] if x["dynamic_range"] == g and x["period"] == p) for g in ranges]
                for p in periods
            ],
            lambda v: f"{100 * v:.0f}%",
        )
    )


CHECKS = {
    "budget_macs": "over the compute budget",
    "budget_bytes": "over the size budget",
    "aggregate_noninferior": "worse overall",
    "no_cohort_regression": "a group got worse",
    "cohort_fmr": "more false matches for a skin tone",
}


def _tone_fmr_ratio(r: dict[str, Any], name: str) -> float:
    inc = r["matchers"][INCUMBENT]["cohort_fmr"]
    c = r["matchers"][name]["cohort_fmr"]
    return max(c[t] / max(inc[t], 1e-9) for t in c)


def _release_table(r: dict[str, Any]) -> str:
    rows = [
        "| Candidate | FNMR | vs production (95% CI) | Regressed cohorts (99%) | MACs | int8 bytes | Gate |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in CANDIDATES:
        x = r["releases"][n]
        fails = [CHECKS[k] for k, ok in x["checks"].items() if not ok]
        reg = x["regressed_cohorts"]
        cohorts = f"all {len(reg)}" if len(reg) > 3 else "; ".join(cohort_name(k) for k in reg)
        rows.append(
            f"| {NAMES[n]} | {pct(x['fnmr'], 2)} | {100 * x['diff']['diff']:+.2f} pts "
            f"({100 * x['diff']['lo']:+.2f} to {100 * x['diff']['hi']:+.2f}) | {cohorts or 'none'} | "
            f"{x['macs'] / 1e6:.1f} M | {x['int8_bytes'] / 1000:.0f} kB | "
            f"{'**passes**' if x['passes'] else 'blocked: ' + ', '.join(fails)} |"
        )
    return "\n".join(rows)


def _process_table(r: dict[str, Any]) -> str:
    rows = [
        "| Release process | Ships | FNMR | Worst cohort | Worst skin-tone FMR vs production | MACs |",
        "|---|---|---|---|---|---|",
    ]
    for p, label in PROCESS.items():
        x = r["release_process"][p]
        rows.append(
            f"| {label} | {NAMES[x['ships']]} | {pct(x['fnmr'], 2)} | {cohort_name(x['worst_cohort'])} {pct(x['worst_cohort_fnmr'])} | "
            f"{_tone_fmr_ratio(r, x['ships']):.2f}x | {x['macs'] / 1e6:.1f} M |"
        )
    return "\n".join(rows)


def _claims_table(checked: list[dict[str, Any]]) -> str:
    rows = ["| # | Claim | Pre-registered | Dev | Observed | Held |", "|---|---|---|---|---|---|"]
    for i, c in enumerate(checked, 1):
        obs = "–" if c["observed"] is None else f"{c['observed']:.4g}"
        rows.append(
            f"| {i} | {c['text']} | {c['op']} {c['value']} | {c['dev']} | {obs} | {'yes' if c['held'] else '**no**'} |"
        )
    return "\n".join(rows)


def _dedup_table(r: dict[str, Any]) -> str:
    rows = [
        "| People enrolled | False flags, 1:1 threshold reused | Scaled threshold | False flags | Missed returning people |",
        "|---|---|---|---|---|",
    ]
    for e in r["dedup"]["measured"]:
        rows.append(
            f"| {e['n']:,} (measured) | {pct(e['fixed_fpir'])} | {e['scaled_threshold']:.3f} | {pct(e['scaled_fpir'])} | {pct(e['scaled_fnir'])} |"
        )
    for e in r["dedup"]["extrapolated"]:
        if e["reachable"]:
            rows.append(
                f"| {e['n']:,} (extrapolated) | {pct(e['fixed_fpir'])} | {e['scaled_threshold']:.3f} | 1.0% by construction | {pct(e['scaled_fnir'])} |"
            )
        else:
            rows.append(f"| {e['n']:,} (extrapolated) | {pct(e['fixed_fpir'])} | no cosine reaches it | – | 100% |")
    return "\n".join(rows)


def write(root: Path | str) -> None:
    root = Path(root)
    cfg = config.load(root)
    dev = json.loads((root / "results" / "dev.json").read_text())
    hp = root / "results" / "heldout.json"
    held = json.loads(hp.read_text()) if hp.exists() else None
    r = held or dev
    split = "held-out" if held else "dev"
    inc = cfg.lab["incidents"]["heldout" if held else "dev"]
    r["_marks"] = [(inc["new_phone"]["week"], "new phone"), (inc["mask_wave"]["week"], "masks")]
    charts(r, split, root / "docs" / "charts")
    samples(cfg, root / "docs" / "samples" / "faces.png")
    claims = yaml.safe_load((root / "configs" / "claims.yml").read_text())["claims"]
    checked = check(r, claims)
    m = r["matchers"][INCUMBENT]
    sysg, sysn, sysp = r["system"]["with_quality_gate"], r["system"]["without_quality_gate"], r["system"]["without_pad"]
    q = r["quantization"]
    ded = r["dedup"]
    mon = r["monitoring"]
    det = mon["detect"]
    lock = json.loads((root / "results" / "heldout.lock").read_text()) if held else {}
    reach = [e for e in ded["measured"] if e["scaled_fnir"] <= 0.05]
    vals = {
        "split": split,
        "status": (
            f"Held-out run once on {lock['date']}: **{sum(c['held'] for c in checked)} of {len(checked)} "
            f"pre-registered claims held** (result hash `{r['result_hash']}`)."
            if held
            else "The held-out worlds have not run yet; the numbers below are from the dev worlds."
        ),
        "fnmr": pct(m["fnmr"], 2),
        "fnmr_lo": pct(m["fnmr_ci"][0], 2),
        "fnmr_hi": pct(m["fnmr_ci"][1], 2),
        "fmr": rate(m["fmr"]),
        "fmr_target": rate(cfg.policy["operating_point"]["fmr"]),
        "fnmr_strict": pct(m["fnmr_strict"], 1),
        "fmr_strict": rate(m["fmr_strict"]),
        "worst_cohort": cohort_name(m["worst_cohort"]),
        "worst_cohort_fnmr": pct(m["worst_cohort_fnmr"]),
        "low_light": pct(m["low_light_fnmr"]),
        "frr": pct(sysg["frr"], 2),
        "frr_nogate": pct(sysn["frr"], 2),
        "frr_nopad": pct(sysp["frr"], 2),
        "captures": f"{sysg['captures_per_transaction']:.2f}",
        "accept_replay": pct(sysg["attack_accept_replay"]),
        "accept_replay_nopad": pct(sysp["attack_accept_replay"]),
        "accept_print": pct(sysg["attack_accept_print"]),
        "accept_print_nopad": pct(sysp["attack_accept_print"]),
        "accept_mask": pct(sysg["attack_accept_mask"]),
        "accept_mask_nopad": pct(sysp["attack_accept_mask"]),
        "apcer_replay": pct(r["pad"]["hybrid"]["apcer_replay"]),
        "apcer_print": pct(r["pad"]["hybrid"]["apcer_print"]),
        "apcer_mask": pct(r["pad"]["hybrid"]["apcer_mask"]),
        "bpcer": pct(r["pad"]["hybrid"]["bpcer"]),
        "apcer_replay_cnn": pct(r["pad"]["cnn"]["apcer_replay"]),
        "apcer_replay_cl": pct(r["pad"]["classical"]["apcer_replay"]),
        "apcer_print_cnn": pct(r["pad"]["cnn"]["apcer_print"]),
        "apcer_print_cl": pct(r["pad"]["classical"]["apcer_print"]),
        "int8_kb": f"{(q['embedder']['int8_bytes'] + q['pad']['int8_bytes']) / 1000:.0f} kB",
        "fp32_kb": f"{(q['embedder']['fp32_bytes'] + q['pad']['fp32_bytes']) / 1000:.0f} kB",
        "int8_fnmr": pct(q["embedder"]["int8_fnmr"], 2),
        "fp32_fnmr": pct(q["embedder"]["fp32_fnmr"], 2),
        "int8_ms": f"{q['embedder']['int8_ms'] + q['pad']['int8_ms']:.2f} ms",
        "fp32_ms": f"{q['embedder']['fp32_ms'] + q['pad']['fp32_ms']:.2f} ms",
        "release_table": _release_table(r),
        "process_table": _process_table(r),
        "dedup_table": _dedup_table(r),
        "fixed_fpir_1k": pct(ded["measured"][0]["fixed_fpir"]),
        "dedup_limit": f"{reach[-1]['n']:,}" if reach else "fewer than 1,000",
        "binary_fnir": pct(ded["binary"]["binary_fnir"]),
        "float_fnir": pct(ded["binary"]["float_fnir"]),
        "rust_rate": f"{ded['binary'].get('rust_comparisons_per_s', 0) / 1e6:,.0f} M",
        "numpy_rate": f"{ded['binary']['numpy_comparisons_per_s'] / 1e6:,.0f} M",
        "mpc_ok": "agrees exactly with" if ded["binary"]["mpc_matches_plaintext"] else "DISAGREES with",
        "phone_aggregate": _weeks(det["new_phone"]["aggregate"]),
        "phone_sliced": _weeks(det["new_phone"]["sliced"]),
        "mask_pad": _weeks(det["mask_wave"]["pad_rejects"]),
        "mask_novelty": _weeks(det["mask_wave"]["novelty"]),
        "false_alarms": str(sum(mon["false_alarms_before_incidents"].values())),
        "claims_table": _claims_table(checked),
        "n_claims": str(len(checked)),
        "held": str(sum(c["held"] for c in checked)),
        "dev_hash": dev["result_hash"],
        "skew_fmr_ratio": f"{max(r['matchers']['skewed']['cohort_fmr'][t] / max(m['cohort_fmr'][t], 1e-9) for t in m['cohort_fmr']):.1f}x",
        "skew_fnmr": pct(r["matchers"]["skewed"]["fnmr"], 2),
        "gate_ships": NAMES[r["release_process"]["full_gate"]["ships"]],
        "gate_fnmr": pct(r["release_process"]["full_gate"]["fnmr"], 2),
        "rt_pred_trained": pct(r["redteam"]["predicted_replay_apcer_trained_range"]),
        "rt_pred_heldout": pct(r["redteam"]["predicted_replay_apcer_heldout_screens"]),
        "rt_trained_range": f"{cfg.world['attacks']['replay']['moire_amplitude'][0]:g} to {cfg.world['attacks']['replay']['moire_amplitude'][1]:g}",
        "rt_heldout_range": f"{cfg.world['heldout_shift']['replay_moire_amplitude'][0]:g} to {cfg.world['heldout_shift']['replay_moire_amplitude'][1]:g}",
        "dedup_20k_fnir": pct(ded["measured"][-1]["scaled_fnir"]),
        "dedup_20k_thr": f"{ded['measured'][-1]['scaled_threshold']:.3f}",
        "dedup_100k_fnir": pct(next((e["scaled_fnir"] for e in ded["extrapolated"] if e["n"] == 100000), None)),
        "dedup_unreachable": f"{min((e['n'] for e in ded['extrapolated'] if not e['reachable']), default=0):,}",
    }
    text = Template((root / "docs" / "README.template.md").read_text()).substitute(vals)
    (root / "README.md").write_text(text)


def _weeks(v: int | None) -> str:
    if v is None:
        return "never"
    return "the same week" if v == 0 else f"{v} week{'s' if v > 1 else ''} later"
