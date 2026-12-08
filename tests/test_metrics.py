import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from fap.dedup.scale import Tail, fit_tail, fpir_from_q, per_comparison_for
from fap.evaluation import metrics
from fap.models.linear import fit
from fap.rng import stream


@settings(max_examples=60)
@given(st.lists(st.floats(-1, 1, allow_nan=False), min_size=50, max_size=2000), st.sampled_from([0.1, 0.01, 0.001]))
def test_threshold_never_exceeds_the_target_fmr(scores, target):
    imp = np.array(scores)
    t = metrics.threshold_at_fmr(imp, target)
    assert metrics.fmr(imp, t) <= target + 1e-12


def test_bpcer_threshold_rejects_at_most_the_target():
    live = stream(1, "l").normal(0.1, 0.05, 5000)
    t = metrics.threshold_at_bpcer(live, 0.02)
    assert np.mean(live >= t) <= 0.02


def test_pad_rates_name_each_attack():
    s = np.array([0.1, 0.2, 0.9, 0.4, 0.95])
    k = np.array([0, 0, 1, 2, 3])
    r = metrics.pad_rates(s, k, 0.5)
    assert r == {"bpcer": 0.0, "apcer_print": 0.0, "apcer_replay": 1.0, "apcer_mask": 0.0}


@given(st.floats(1e-4, 0.2), st.integers(1, 10**8))
def test_per_comparison_rate_inverts_fpir(fpir, n):
    q = per_comparison_for(fpir, n)
    assert abs(fpir_from_q(q, n) - fpir) < 1e-6


def test_tail_threshold_rises_with_gallery_size():
    imp = stream(2, "t").normal(0, 0.1, 400_000)
    tail = fit_tail(imp, top=1e-2)
    ts = [tail.threshold_for(per_comparison_for(0.01, n)) for n in (10**3, 10**5, 10**7)]
    assert ts[0] < ts[1] < ts[2]
    assert abs(tail.q(tail.threshold_for(1e-6)) - 1e-6) < 1e-9
    # a Gaussian tail: the 1e-6 point of N(0, 0.1) is about 0.475
    assert abs(tail.threshold_for(1e-6) - 0.475) < 0.08
    assert Tail(-100.0, 0.0, 0.0, 0.0).threshold_for(1e-300) == 1.0


def test_logistic_regression_separates():
    g = stream(3, "lr")
    x = np.vstack([g.normal(-1, 1, (300, 2)), g.normal(1, 1, (300, 2))])
    y = np.r_[np.zeros(300), np.ones(300)]
    m = fit(x, y)
    assert np.mean((m.prob(x) > 0.5) == y) > 0.85
