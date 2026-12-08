"""fap: the study, the models and the service.

fap train        train every embedder variant and the PAD network on dev training identities (~15 min on 2 CPUs)
fap calibrate    int8 conversion, fitted helpers and thresholds on dev calibration identities
fap dev          evaluate on dev test identities; writes results/dev.json and prints its hash
fap heldout      the one held-out run (refuses a second time)
fap claims       pre-registered claims against the latest results
fap readme       regenerate README.md and docs/ from results/
fap serve        run the Face Auth service
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fap")
    ap.add_argument("command", choices=["train", "calibrate", "dev", "heldout", "claims", "readme", "serve"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--only", nargs="*", help="train: only these models")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root)
    say = (lambda s: None) if a.quiet else (lambda s: print(s, file=sys.stderr))
    from fap import config

    cfg = config.load(root)
    if a.command == "train":
        import torch

        from fap.models import train

        torch.set_num_threads(2)
        names = a.only or ["pad", "arcface", *cfg.train["embedders"]]
        for n in dict.fromkeys(names):
            m, card = train.train_pad(cfg, say) if n == "pad" else train.train_embedder(cfg, n, say)
            train.save(root, m, card)
            print(f"{n}: {card['train_seconds']} s, final loss {card['loss_curve'][-1]}")
    elif a.command == "calibrate":
        from fap.evaluation import calibrate
        from fap.lab.evaluate import CANDIDATES, INCUMBENT

        calibrate.fit(cfg, [INCUMBENT, *CANDIDATES], say)
        print("models/operating_points.json written")
    elif a.command == "dev":
        from fap.lab import study

        print("dev hash", study.write(root, "dev", study.run(cfg, "dev", say)))
    elif a.command == "heldout":
        from fap.lab import claims

        try:
            rec = claims.run_heldout(root, say)
        except claims.HeldoutLocked as e:
            print(e, file=sys.stderr)
            return 2
        print(f"held-out: {rec['held']} of {len(rec['claims'])} claims held (hash {rec['hash']})")
    elif a.command == "claims":
        from fap.lab import claims

        split, checked = claims.latest(root)
        print(json.dumps({"split": split, "claims": checked}, indent=1))
    elif a.command == "readme":
        from fap.lab import report

        report.write(root)
    elif a.command == "serve":
        import uvicorn

        from fap.serving.app import create_app

        uvicorn.run(create_app(root), host="0.0.0.0", port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
