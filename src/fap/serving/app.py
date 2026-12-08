"""Face Auth as a service: the same models, helpers and thresholds the study measured, behind HTTP.

POST /v1/verify     {"enrolment": <base64 image>, "selfie": <base64 image>} -> accept or reject, with the reason
POST /v1/enrol      {"person": "p-1", "image": <base64>} -> adds to the duplicate-check gallery
POST /v1/duplicate  {"image": <base64>} -> whether this person looks already enrolled, at the gallery-size threshold
GET  /healthz, /metrics

On a phone this runs on-device; the service exists so the flow can be exercised end to end and load-tested.
"""

from __future__ import annotations

import base64
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from fap import config
from fap.dedup.scale import Tail, per_comparison_for
from fap.evaluation import calibrate
from fap.models import linear, train
from fap.quality import measures


class VerifyRequest(BaseModel):
    enrolment: str = Field(description="base64 PNG or JPEG")
    selfie: str = Field(description="base64 PNG or JPEG")


class EnrolRequest(BaseModel):
    person: str = Field(min_length=1, max_length=64)
    image: str


class DuplicateRequest(BaseModel):
    image: str


def decode(b64: str, size: int) -> np.ndarray:
    try:
        buf = np.frombuffer(base64.b64decode(b64, validate=True), np.uint8)
    except ValueError:
        raise HTTPException(422, "image is not valid base64") from None
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(422, "image could not be decoded as PNG or JPEG")
    if img.shape[:2] != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def encode(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode()


class Engine:
    def __init__(self, root: Path):
        torch.set_num_threads(1)
        self.cfg = config.load(root)
        self.ops = calibrate.load(self.cfg)
        self.q = calibrate.int8_models(self.cfg, ["arcface"])
        m = self.ops["matchers"]["arcface"]
        self.thr, self.gate, self.gate_thr = (
            m["threshold"],
            linear.Logistic.from_dict(m["quality_gate"]),
            m["quality_threshold"],
        )
        self.pad_thr = self.ops["pad"]["thresholds"]["hybrid"]
        self.tail = Tail(**self.ops["dedup_tail"])
        self.size = self.cfg.world["image_size"]
        self.gallery: dict[str, np.ndarray] = {}

    def embed(self, img: np.ndarray) -> np.ndarray:
        return train.embed(self.q["arcface"], img[None])[0]

    def pad(self, img: np.ndarray) -> float:
        cnn, _, hand = calibrate.pad_inputs(self.q["pad"], img[None])
        return float(calibrate.pad_score("hybrid", self.ops["pad"]["models"], cnn, hand)[0])

    def verify(self, enrol: np.ndarray, selfie: np.ndarray) -> dict[str, Any]:
        risk = float(self.gate.prob(measures.quality(selfie)[None])[0])
        if risk > self.gate_thr:
            return {
                "decision": "retake",
                "reason": "capture quality: too dark, blurred or off-centre",
                "quality_risk": round(risk, 4),
            }
        attack = self.pad(selfie)
        if attack >= self.pad_thr:
            return {
                "decision": "reject",
                "reason": "presentation attack suspected",
                "attack_score": round(attack, 4),
                "quality_risk": round(risk, 4),
            }
        score = float(self.embed(enrol) @ self.embed(selfie))
        ok = score >= self.thr
        return {
            "decision": "accept" if ok else "reject",
            "reason": None if ok else "face does not match enrolment",
            "match_score": round(score, 4),
            "threshold": round(self.thr, 4),
            "attack_score": round(attack, 4),
            "quality_risk": round(risk, 4),
        }

    def duplicate(self, img: np.ndarray) -> dict[str, Any]:
        n = max(1, len(self.gallery))
        thr = self.tail.threshold_for(per_comparison_for(self.cfg.policy["dedup"]["fpir_target"], n))
        if not self.gallery:
            return {"duplicate": False, "gallery_size": 0, "threshold": round(thr, 4)}
        e = self.embed(img)
        people = list(self.gallery)
        sims = np.stack([self.gallery[p] for p in people]) @ e
        best = int(sims.argmax())
        dup = bool(sims[best] >= thr)
        return {
            "duplicate": dup,
            "closest": people[best] if dup else None,
            "score": round(float(sims[best]), 4),
            "threshold": round(thr, 4),
            "gallery_size": n,
        }


def create_app(root: Path | str = ".", engine: Engine | None = None) -> FastAPI:
    eng = engine or Engine(Path(root))
    counts: Counter[str] = Counter()
    latency: list[float] = []
    app = FastAPI(title="face-auth-proving-ground", version="1.0.0")

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, "threshold": round(eng.thr, 4), "gallery_size": len(eng.gallery)}

    @app.post("/v1/verify")
    def verify(req: VerifyRequest) -> dict[str, Any]:
        t = time.perf_counter()
        out = eng.verify(decode(req.enrolment, eng.size), decode(req.selfie, eng.size))
        latency.append(time.perf_counter() - t)
        counts[out["decision"]] += 1
        return out

    @app.post("/v1/enrol", status_code=201)
    def enrol(req: EnrolRequest) -> dict[str, Any]:
        img = decode(req.image, eng.size)
        dup = eng.duplicate(img)
        if dup["duplicate"]:
            raise HTTPException(409, f"looks already enrolled (score {dup['score']} >= {dup['threshold']})")
        eng.gallery[req.person] = eng.embed(img)
        counts["enrolled"] += 1
        return {"person": req.person, "gallery_size": len(eng.gallery)}

    @app.post("/v1/duplicate")
    def duplicate(req: DuplicateRequest) -> dict[str, Any]:
        return eng.duplicate(decode(req.image, eng.size))

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        lines = ["# TYPE fap_decisions_total counter"]
        lines += [f'fap_decisions_total{{decision="{k}"}} {v}' for k, v in sorted(counts.items())]
        lines.append("# TYPE fap_verify_seconds summary")
        lines.append(f"fap_verify_seconds_count {len(latency)}")
        lines.append(f"fap_verify_seconds_sum {sum(latency):.6f}")
        lines.append(f"fap_gallery_size {len(eng.gallery)}")
        return "\n".join(lines) + "\n"

    return app
