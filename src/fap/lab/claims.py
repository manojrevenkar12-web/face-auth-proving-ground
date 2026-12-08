"""Pre-registered claims and the one-time held-out run.

configs/claims.yml is written from the dev results and committed before `fap heldout` runs. The held-out run
writes results/heldout.lock with the hash of the claims file first; a second run refuses.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from fap import config
from fap.lab import study

OPS = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: a == b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
}


class HeldoutLocked(RuntimeError):
    pass


def lookup(result: dict[str, Any], path: str) -> float:
    cur: Any = result
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return float(cur)


def check(result: dict[str, Any], claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for c in claims:
        try:
            v = lookup(result, c["metric"])
            held = bool(OPS[c["op"]](v, c["value"]))
        except (KeyError, IndexError, TypeError):
            v, held = None, False
        out.append({**c, "observed": None if v is None else round(v, 4), "held": held})
    return out


def load_claims(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / "configs" / "claims.yml").read_text())


def claims_hash(root: Path) -> str:
    return hashlib.sha256((root / "configs" / "claims.yml").read_bytes()).hexdigest()[:16]


def run_heldout(root: Path, progress=print) -> dict[str, Any]:
    lock = root / "results" / "heldout.lock"
    if lock.exists():
        raise HeldoutLocked("the held-out worlds have run once; their results are final")
    cl = load_claims(root)
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps({"claims_sha": claims_hash(root), "date": datetime.now(UTC).date().isoformat()}) + "\n")
    out = study.run(config.load(root), "heldout", progress)
    h = study.write(root, "heldout", out)
    checked = check(out, cl["claims"])
    record = {"hash": h, "claims_sha": claims_hash(root), "claims": checked, "held": sum(c["held"] for c in checked)}
    (root / "results" / "heldout_claims.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def latest(root: Path) -> tuple[str, list[dict[str, Any]]]:
    cl = load_claims(root)
    for name in ("heldout", "dev"):
        p = root / "results" / f"{name}.json"
        if p.exists():
            return name, check(json.loads(p.read_text()), cl["claims"])
    raise FileNotFoundError("no results yet: run `msp dev`")
