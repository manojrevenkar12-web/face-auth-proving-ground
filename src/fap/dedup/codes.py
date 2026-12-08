"""Binary face codes and 1:N nearest search, in numpy or through the Rust kernel.

A code is the sign of a fixed random projection of the embedding (SimHash): Hamming distance between codes
tracks the angle between embeddings, and XOR-plus-popcount is what secret-shared comparison does cheaply.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from fap.rng import stream

KERNEL = Path(__file__).resolve().parents[3] / "kernels" / "hamming" / "target" / "release" / "hamming-search"


def projection(dim: int, bits: int, seed: int = 0) -> np.ndarray:
    return stream(seed, f"simhash:{dim}:{bits}").normal(0, 1, (dim, bits))


def pack(emb: np.ndarray, proj: np.ndarray) -> np.ndarray:
    """[n, dim] embeddings -> [n, bits/64] uint64 codes."""
    bits = (emb @ proj) > 0
    return np.packbits(bits, axis=1, bitorder="little").view(np.uint64)


def nearest_numpy(gallery: np.ndarray, queries: np.ndarray, block: int = 256) -> tuple[np.ndarray, np.ndarray]:
    dist = np.empty(len(queries), np.uint32)
    idx = np.empty(len(queries), np.uint32)
    for i in range(0, len(queries), block):
        x = queries[i : i + block, None, :] ^ gallery[None, :, :]
        d = np.bitwise_count(x).sum(-1)
        idx[i : i + block] = d.argmin(1)
        dist[i : i + block] = d.min(1)
    return dist, idx


def kernel_available() -> bool:
    return KERNEL.exists() and os.access(KERNEL, os.X_OK)


def nearest_rust(gallery: np.ndarray, queries: np.ndarray, threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
    if not kernel_available():
        raise FileNotFoundError(f"build the kernel first: cargo build --release in {KERNEL.parents[2]}")
    words = gallery.shape[1]
    header = np.array([len(gallery), len(queries), words], "<u4").tobytes()
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.bin", Path(d) / "out.bin"
        src.write_bytes(header + gallery.astype("<u8").tobytes() + queries.astype("<u8").tobytes())
        subprocess.run([str(KERNEL), str(src), str(dst), str(threads)], check=True)
        out = np.frombuffer(dst.read_bytes(), "<u4").reshape(-1, 2)
    return out[:, 0].copy(), out[:, 1].copy()
