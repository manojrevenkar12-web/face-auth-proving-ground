import numpy as np

from fap.rng import stream
from fap.world import faces


def test_same_seed_same_face(cfg):
    w = cfg.world
    a = faces.live(w, faces.identity(w, 1, 7), faces.capture_conditions(w, stream(1, "x"), "mid"), stream(1, "y"))
    b = faces.live(w, faces.identity(w, 1, 7), faces.capture_conditions(w, stream(1, "x"), "mid"), stream(1, "y"))
    assert a.shape == (w["image_size"], w["image_size"], 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)


def test_identities_differ_and_captures_vary(cfg):
    w = cfg.world
    g = stream(2, "c")
    c = faces.capture_conditions(w, g, "enrol")
    a = faces.live(w, faces.identity(w, 1, 1), c, stream(3, "n")).astype(float)
    b = faces.live(w, faces.identity(w, 1, 2), c, stream(3, "n")).astype(float)
    assert np.abs(a - b).mean() > 3


def test_low_light_is_darker(cfg):
    w = cfg.world
    who = faces.identity(w, 1, 3)
    g = stream(4, "c")
    c = faces.capture_conditions(w, g, "high")
    bright = faces.live(w, who, c, stream(5, "n"))
    from dataclasses import replace

    dark = faces.live(w, who, replace(c, exposure=c.exposure * 0.4), stream(5, "n"))
    assert dark.mean() < bright.mean() * 0.6


def test_every_attack_renders(cfg):
    w = cfg.world
    who = faces.identity(w, 1, 4)
    for k in faces.ATTACKS:
        g = stream(6, k)
        img = faces.attack(w, k, who, faces.capture_conditions(w, g, "mid"), g)
        assert img.shape == (w["image_size"], w["image_size"], 3)
