"""Exercise a running Face Auth service with synthetic faces: a genuine user, an impostor and a replay."""

from __future__ import annotations

import json
import sys
import urllib.request

from fap import config
from fap.rng import stream
from fap.serving.app import encode
from fap.world import faces


def post(base: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def main() -> int:
    base = sys.argv[1].rstrip("/")
    w = config.load(".").world
    g = stream(42, "smoke")
    alice, bob = faces.identity(w, 42, 1), faces.identity(w, 42, 2)
    enrol = encode(faces.live(w, alice, faces.capture_conditions(w, g, "enrol"), g))
    selfie = encode(faces.live(w, alice, faces.capture_conditions(w, g, "high"), g))
    other = encode(faces.live(w, bob, faces.capture_conditions(w, g, "high"), g))
    replay = encode(faces.attack(w, "replay", alice, faces.capture_conditions(w, g, "high"), g))
    results = {
        "genuine": post(base, "/v1/verify", {"enrolment": enrol, "selfie": selfie}),
        "impostor": post(base, "/v1/verify", {"enrolment": enrol, "selfie": other}),
        "replay": post(base, "/v1/verify", {"enrolment": enrol, "selfie": replay}),
    }
    for k, v in results.items():
        print(k, v)
    assert results["impostor"]["decision"] != "accept", results["impostor"]
    assert results["replay"]["decision"] != "accept", results["replay"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
