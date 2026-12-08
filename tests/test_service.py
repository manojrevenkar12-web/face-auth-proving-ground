import pytest
from fastapi.testclient import TestClient

from fap.rng import stream
from fap.serving.app import create_app, encode
from fap.world import faces

from .conftest import ROOT


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(ROOT))


@pytest.fixture(scope="module")
def imgs(cfg):
    w = cfg.world
    g = stream(77, "svc")
    a, b = faces.identity(w, 77, 1), faces.identity(w, 77, 2)
    return {
        "enrol": encode(faces.live(w, a, faces.capture_conditions(w, g, "enrol"), g)),
        "selfie": encode(faces.live(w, a, faces.capture_conditions(w, g, "enrol"), g)),
        "other": encode(faces.live(w, b, faces.capture_conditions(w, g, "enrol"), g)),
        "other_enrol": encode(faces.live(w, b, faces.capture_conditions(w, g, "enrol"), g)),
        "replay": encode(faces.attack(w, "replay", a, faces.capture_conditions(w, g, "high"), g)),
    }


def test_health(client):
    assert client.get("/healthz").json()["ok"]


def test_genuine_accepted_impostor_and_replay_rejected(client, imgs):
    ok = client.post("/v1/verify", json={"enrolment": imgs["enrol"], "selfie": imgs["selfie"]}).json()
    assert ok["decision"] == "accept", ok
    imp = client.post("/v1/verify", json={"enrolment": imgs["enrol"], "selfie": imgs["other"]}).json()
    assert imp["decision"] != "accept"
    rep = client.post("/v1/verify", json={"enrolment": imgs["enrol"], "selfie": imgs["replay"]}).json()
    assert rep["decision"] != "accept"


def test_bad_images_are_422(client):
    assert client.post("/v1/verify", json={"enrolment": "%%%", "selfie": "aGVsbG8="}).status_code == 422
    assert client.post("/v1/verify", json={"enrolment": "aGVsbG8=", "selfie": "aGVsbG8="}).status_code == 422


def test_duplicate_enrolment_is_refused(client, imgs):
    assert client.post("/v1/enrol", json={"person": "a", "image": imgs["enrol"]}).status_code == 201
    assert client.post("/v1/enrol", json={"person": "b", "image": imgs["other"]}).status_code == 201
    again = client.post("/v1/enrol", json={"person": "a2", "image": imgs["selfie"]})
    assert again.status_code == 409
    assert client.post("/v1/duplicate", json={"image": imgs["other_enrol"]}).json()["duplicate"]
    assert "fap_decisions_total" in client.get("/metrics").text
