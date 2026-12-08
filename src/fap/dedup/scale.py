"""Uniqueness at scale: how a duplicate check behaves as the enrolled set grows.

A new sign-up is compared with everyone enrolled. With a per-comparison false match rate q at threshold t,
the chance that a genuinely new person collides with somebody is FPIR(N) = 1 - (1 - q(t))^N. A threshold
picked for 1:1 authentication (q around 1e-4) flags almost every newcomer once N reaches tens of thousands.
Keeping FPIR fixed means raising t as N grows, which costs missed duplicates (FNIR).

Up to the gallery size we can render, rates are measured. Beyond it, q(t) comes from a fit to the far tail of
measured impostor scores, and the README labels those numbers as extrapolated. The fit is quadratic in the
log survival function (a Gaussian-shaped tail): in dev it predicted the measured 1:20,000 threshold within
0.01, where an exponential tail overshot by 0.04.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tail:
    """Impostor-score survival above t_min: log q(t) = a t^2 + b t + c (a < 0)."""

    a: float
    b: float
    c: float
    t_min: float

    def q(self, t: float) -> float:
        t = max(t, self.t_min)
        return float(min(1.0, np.exp(self.a * t * t + self.b * t + self.c)))

    def threshold_for(self, per_comparison: float) -> float:
        """Threshold whose per-comparison false match rate is `per_comparison`; 1.0 when no cosine reaches it."""
        if per_comparison >= self.q(self.t_min):
            return self.t_min
        disc = self.b**2 - 4 * self.a * (self.c - np.log(per_comparison))
        if disc < 0:
            return 1.0
        roots = [(-self.b - s * np.sqrt(disc)) / (2 * self.a) for s in (1, -1)]
        vertex = -self.b / (2 * self.a)
        above = [r for r in roots if r >= vertex]
        return float(min(1.0, min(above))) if above else 1.0


def fit_tail(impostor: np.ndarray, top: float = 1e-3, min_count: int = 10) -> Tail:
    s = np.sort(impostor)[::-1]
    m = len(s)
    ks = np.unique(np.logspace(np.log10(min_count), np.log10(max(min_count + 1, m * top)), 60).astype(int))
    t = s[ks - 1]
    a, b, c = np.polyfit(t, np.log(ks / m), 2)
    if a >= 0:  # degenerate fit: fall back to a straight line (exponential tail)
        b, c = np.polyfit(t, np.log(ks / m), 1)
        a = -1e-9
    return Tail(float(a), float(b), float(c), float(t.min()))


def per_comparison_for(fpir: float, n: int) -> float:
    return 1 - (1 - fpir) ** (1 / n)


def fpir_from_q(q: float, n: int) -> float:
    return 1 - (1 - q) ** n


def measured(
    gallery: np.ndarray, newcomers: np.ndarray, dups: np.ndarray, dup_owner: np.ndarray, n: int, thr: float
) -> dict[str, float]:
    """FPIR over genuinely new people and FNIR over returning people, against the first n enrolments.

    dups[i] is a second enrolment capture of the person enrolled at gallery row dup_owner[i] (< n).
    """
    g = gallery[:n]
    new_best = (newcomers @ g.T).max(1)
    own = (dups * g[dup_owner]).sum(1)
    best_other = (dups @ g.T).max(1)
    flagged = np.maximum(own, best_other) >= thr
    return {"fpir": float(np.mean(new_best >= thr)), "fnir": float(np.mean(~flagged))}
