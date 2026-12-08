from dataclasses import replace

import numpy as np

from fap.quality import measures
from fap.rng import stream
from fap.world import faces


def test_blur_lowers_sharpness_and_dark_lowers_brightness(cfg):
    w = cfg.world
    who = faces.identity(w, 1, 11)
    c = faces.capture_conditions(w, stream(1, "q"), "high")
    sharp = measures.quality(faces.live(w, who, replace(c, blur=0.0), stream(2, "n")))
    blurred = measures.quality(faces.live(w, who, replace(c, blur=1.5), stream(2, "n")))
    dark = measures.quality(faces.live(w, who, replace(c, exposure=0.3), stream(2, "n")))
    i = measures.QUALITY.index
    assert blurred[i("sharpness")] < sharp[i("sharpness")]
    assert dark[i("brightness")] < sharp[i("brightness")]


def test_replay_carries_a_periodic_peak(cfg):
    w = cfg.world
    who = faces.identity(w, 1, 12)
    peaks = {"live": [], "replay": []}
    for j in range(20):
        g = stream(j, "pk")
        c = faces.capture_conditions(w, g, "high")
        peaks["live"].append(measures.pad_features(faces.live(w, who, c, g))[1])
        peaks["replay"].append(measures.pad_features(faces.attack(w, "replay", who, c, g))[1])
    assert np.mean(peaks["replay"]) > np.mean(peaks["live"])
