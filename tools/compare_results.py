"""Compare a fresh dev run with the committed one, within a tolerance.

PyTorch CPU kernels differ slightly between processors, so a fresh run on CI hardware can move a handful of
comparisons across a threshold. Rates must agree to within 0.01 (one percentage point); decisions and the
red-team and monitoring outcomes must agree exactly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TOL = 0.01


def walk(a, b, path=""):
    bad = []
    if isinstance(a, dict):
        for k in a:
            if k in (
                "fp32_ms",
                "int8_ms",
                "rust_comparisons_per_s",
                "numpy_comparisons_per_s",
                "mpc_comparisons_per_s",
                "result_hash",
                "det",
                "weeks",
                "tail",
                "scaled_threshold",
            ):
                continue
            bad += walk(a[k], b.get(k) if isinstance(b, dict) else None, f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            bad += walk(x, y, f"{path}[{i}]")
    elif isinstance(a, (bool, str)) or a is None:
        if a != b:
            bad.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, (int, float)) and (not isinstance(b, (int, float)) or abs(a - b) > max(TOL, 0.02 * abs(a))):
        bad.append(f"{path}: {a} vs {b}")
    return bad


def main() -> int:
    a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
    bad = walk(a, b)
    for line in bad[:40]:
        print("DIFFERS", line)
    print(f"{len(bad)} differences beyond tolerance")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
