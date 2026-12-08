"""Biometric evaluation: verification error rates, operating points, cohorts and presentation-attack metrics.

Vocabulary follows ISO/IEC 19795 and 30107-3: FMR (false match rate), FNMR (false non-match rate),
APCER (attacks accepted as live, per attack type) and BPCER (live users rejected as attacks).
Thresholds are always chosen on calibration identities and applied unchanged to test identities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fap.rng import stream
from fap.world.dataset import DEVICES, KINDS, Images


@dataclass
class Pairs:
    """Selfie-to-enrolment comparisons for a set of identities."""

    genuine: np.ndarray  # [s] score of each selfie against its own enrolment
    impostor: np.ndarray  # [s, e] score of each selfie against every enrolment (own column masked as nan)
    selfie_uid: np.ndarray
    selfie_tone: np.ndarray
    selfie_device: np.ndarray
    selfie_low_light: np.ndarray
    enrol_uid: np.ndarray
    enrol_tone: np.ndarray

    def impostor_flat(self, same_tone: int | None = None) -> np.ndarray:
        m = ~np.isnan(self.impostor)
        if same_tone is not None:
            m &= (self.selfie_tone[:, None] == same_tone) & (self.enrol_tone[None, :] == same_tone)
        return self.impostor[m]


def pairs(emb: np.ndarray, ds: Images) -> Pairs:
    """emb and ds over live images only; the enrolment capture is device 'enrol'."""
    enrol = ds.device == DEVICES.index("enrol")
    order = np.argsort(ds.uid[enrol], kind="stable")
    e_emb, e_uid, e_tone = emb[enrol][order], ds.uid[enrol][order], ds.tone[enrol][order]
    s = ~enrol
    sim = (emb[s] @ e_emb.T).astype(np.float64)
    col = np.searchsorted(e_uid, ds.uid[s])
    rows = np.arange(sim.shape[0])
    genuine = sim[rows, col].copy()
    sim[rows, col] = np.nan
    return Pairs(genuine, sim, ds.uid[s], ds.tone[s], ds.device[s], ds.low_light[s], e_uid, e_tone)


def threshold_at_fmr(impostor: np.ndarray, fmr: float) -> float:
    """Smallest threshold whose false match rate on these impostor scores is at most `fmr`."""
    s = np.sort(impostor)[::-1]
    k = int(np.floor(fmr * len(s)))
    return float(s[k]) + 1e-9 if k < len(s) else float(s[-1])


def fnmr(genuine: np.ndarray, thr: float) -> float:
    return float(np.mean(genuine < thr)) if len(genuine) else float("nan")


def fmr(impostor: np.ndarray, thr: float) -> float:
    return float(np.mean(impostor >= thr)) if len(impostor) else float("nan")


def bootstrap_fnmr(p: Pairs, thr: float, seed: int, n: int = 500) -> tuple[float, float]:
    """95% interval for FNMR, resampling identities (a person's selfies are not independent)."""
    ids = np.unique(p.selfie_uid)
    fails = np.array([np.sum(p.genuine[p.selfie_uid == u] < thr) for u in ids], float)
    counts = np.array([np.sum(p.selfie_uid == u) for u in ids], float)
    g = stream(seed, "bootstrap-fnmr")
    idx = g.integers(0, len(ids), (n, len(ids)))
    rates = fails[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return float(lo), float(hi)


def paired_diff(
    a: Pairs,
    b: Pairs,
    thr_a: float,
    thr_b: float,
    seed: int,
    n: int = 500,
    mask: np.ndarray | None = None,
    level: float = 0.95,
) -> dict[str, float]:
    """FNMR(b) - FNMR(a) on the same selfies (optionally a subset), with an interval from resampling identities."""
    m = np.ones(len(a.genuine), bool) if mask is None else mask
    ids = np.unique(a.selfie_uid[m])
    fa = np.array([np.sum(a.genuine[m & (a.selfie_uid == u)] < thr_a) for u in ids], float)
    fb = np.array([np.sum(b.genuine[m & (b.selfie_uid == u)] < thr_b) for u in ids], float)
    cnt = np.array([np.sum(m & (a.selfie_uid == u)) for u in ids], float)
    g = stream(seed, "bootstrap-diff")
    idx = g.integers(0, len(ids), (n, len(ids)))
    d = (fb[idx].sum(1) - fa[idx].sum(1)) / cnt[idx].sum(1)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(d, [tail, 100 - tail])
    return {"diff": float((fb.sum() - fa.sum()) / cnt.sum()), "lo": float(lo), "hi": float(hi)}


COHORTS = [(t, d) for t in range(3) for d in (1, 2, 3)]


def cohort_fnmr(p: Pairs, thr: float) -> dict[str, float]:
    out = {}
    for t, d in COHORTS:
        m = (p.selfie_tone == t) & (p.selfie_device == d)
        out[f"tone{t}_{DEVICES[d]}"] = fnmr(p.genuine[m], thr)
    return out


def cohort_fmr(p: Pairs, thr: float) -> dict[str, float]:
    return {f"tone{t}": fmr(p.impostor_flat(same_tone=t), thr) for t in range(3)}


def det(p: Pairs, points: int = 40) -> list[tuple[float, float]]:
    imp = p.impostor_flat()
    out = []
    for f in np.logspace(-5, -0.5, points):
        t = threshold_at_fmr(imp, f)
        out.append((float(f), fnmr(p.genuine, t)))
    return out


def threshold_at_bpcer(live_scores: np.ndarray, bpcer: float) -> float:
    """Attack-score threshold that rejects at most `bpcer` of live presentations."""
    return float(np.quantile(live_scores, 1 - bpcer)) + 1e-9


def pad_rates(scores: np.ndarray, kind: np.ndarray, thr: float) -> dict[str, float]:
    out = {"bpcer": float(np.mean(scores[kind == 0] >= thr))}
    for k, name in enumerate(KINDS):
        if k and np.any(kind == k):
            out[f"apcer_{name}"] = float(np.mean(scores[kind == k] < thr))
    return out
