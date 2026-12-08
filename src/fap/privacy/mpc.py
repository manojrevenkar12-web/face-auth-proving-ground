"""Comparing binary codes without revealing them: two-party additive secret sharing with Beaver triples.

Each bit of the query and of every enrolled code is split into two random shares that sum to the bit modulo
2^16; neither party learns anything from its share alone. Hamming distance is sum(a + b - 2ab), so the only
non-linear step is the product ab, computed with a Beaver triple from a dealer. Only the distance is opened.
World's production system is a different, three-party GPU protocol that opens only match/no-match; this
module shows the arithmetic and is tested to agree with the plaintext distance exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MOD = 1 << 16


@dataclass
class Shared:
    a: np.ndarray  # party A's share
    b: np.ndarray  # party B's share

    def open(self) -> np.ndarray:
        return (self.a.astype(np.int64) + self.b) % MOD


def share(x: np.ndarray, g: np.random.Generator) -> Shared:
    r = g.integers(0, MOD, x.shape, dtype=np.int64)
    return Shared(r, (x.astype(np.int64) - r) % MOD)


def _mul(x: Shared, y: Shared, g: np.random.Generator) -> Shared:
    """Elementwise product of two shared vectors with one Beaver triple per element."""
    u = g.integers(0, MOD, x.a.shape, dtype=np.int64)
    v = g.integers(0, MOD, x.a.shape, dtype=np.int64)
    uv, us, vs = share(u * v % MOD, g), share(u, g), share(v, g)
    # the parties open d = x - u and e = y - v; these reveal nothing because u and v are uniform
    d = (x.a - us.a + x.b - us.b) % MOD
    e = (y.a - vs.a + y.b - vs.b) % MOD
    za = (uv.a + d * vs.a + e * us.a + d * e) % MOD
    zb = (uv.b + d * vs.b + e * us.b) % MOD
    return Shared(za, zb)


def hamming(query_bits: np.ndarray, gallery_bits: np.ndarray, g: np.random.Generator) -> np.ndarray:
    """Hamming distance from one query to each gallery code, with both sides secret-shared. Returns opened distances."""
    q = share(np.broadcast_to(query_bits, gallery_bits.shape), g)
    db = share(gallery_bits, g)
    prod = _mul(q, db, g)
    da = (q.a + db.a - 2 * prod.a).sum(1) % MOD
    dbb = (q.b + db.b - 2 * prod.b).sum(1) % MOD
    return Shared(da, dbb).open()
