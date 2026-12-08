import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fap.dedup import codes
from fap.privacy import mpc
from fap.rng import stream


def _emb(n, seed=0):
    e = stream(seed, "e").normal(size=(n, 128))
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def test_codes_preserve_closeness():
    e = _emb(2)
    near = e[0] + 0.05 * e[1]
    p = codes.projection(128, 256)
    c = codes.pack(np.vstack([e, near / np.linalg.norm(near)]), p)
    d, i = codes.nearest_numpy(c[:2], c[2:])
    assert i[0] == 0 and d[0] < 40


@pytest.mark.skipif(not codes.kernel_available(), reason="Rust kernel not built")
def test_rust_kernel_matches_numpy():
    c = codes.pack(_emb(3000, 1), codes.projection(128, 256))
    d1, i1 = codes.nearest_numpy(c[200:], c[:200])
    d2, i2 = codes.nearest_rust(c[200:], c[:200], threads=2)
    assert np.array_equal(d1, d2) and np.array_equal(i1, i2)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.integers(1, 40), st.integers(8, 300))
def test_secret_shared_distance_equals_plaintext(seed, n, bits):
    g = stream(seed, "mpc")
    db = g.integers(0, 2, (n, bits))
    q = g.integers(0, 2, bits)
    assert np.array_equal(mpc.hamming(q, db, g), (db != q).sum(1))


def test_one_share_alone_looks_random():
    g = stream(9, "share")
    zeros = mpc.share(np.zeros(20000, np.int64), g)
    ones = mpc.share(np.ones(20000, np.int64), g)
    # party A's share has the same distribution whatever the secret
    assert abs(zeros.a.mean() - ones.a.mean()) < mpc.MOD * 0.01
