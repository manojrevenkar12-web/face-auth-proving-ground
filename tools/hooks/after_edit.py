"""Claude Code PostToolUse hook: after an edit, say what must be retrained or regenerated."""

from __future__ import annotations

import json
import sys


def main() -> int:
    path = (json.load(sys.stdin).get("tool_input") or {}).get("file_path", "")
    if "/src/fap/world/" in path or "/configs/world.yml" in path:
        print(
            "The world changed: delete data/, then `fap train`, `fap calibrate`, `fap dev`, `fap readme`, and commit "
            "models/, results/dev.json, README.md and docs/ together."
        )
    elif "/src/fap/models/" in path or "/configs/train.yml" in path:
        print("Training changed: `fap train --only <model>`, `fap calibrate`, `fap dev`, `fap readme`.")
    elif any(
        w in path
        for w in (
            "/src/fap/evaluation/",
            "/src/fap/lab/",
            "/src/fap/dedup/",
            "/src/fap/monitoring/",
            "/configs/policy.yml",
            "/configs/lab.yml",
        )
    ):
        print("Evaluation changed: run the tests, `fap calibrate` if thresholds moved, `fap dev`, `fap readme`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
