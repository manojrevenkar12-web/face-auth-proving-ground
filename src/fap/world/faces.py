# pyright: reportArgumentType=false, reportCallIssue=false, reportReturnType=false
"""Synthetic faces: identities, captures and presentation attacks.

No real face appears anywhere in this repository. An identity is a set of geometric and texture parameters;
a capture renders it through a camera (pose, light, exposure, blur, noise, compression, occlusion). Attacks
render the victim's photo through a medium (paper or a screen) before the camera sees it, or put a mask on
a live head. The point is not realism but control: every factor that breaks real face systems is a dial here,
and the truth (who, which camera, which attack) is always known.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from fap.rng import stream

ATTACKS = ("print", "replay", "mask")


@dataclass(frozen=True)
class Identity:
    uid: int
    tone: int  # skin-tone cohort index
    p: dict[str, float]
    texture: np.ndarray  # low-frequency skin field, [8, 8]
    marks: np.ndarray  # moles and freckles: [k, 3] (x, y, r) in face coordinates


@dataclass(frozen=True)
class Capture:
    device: str  # "enrol", "high", "mid", "low"
    yaw: float
    roll: float
    dx: float
    dy: float
    scale: float
    exposure: float
    light_angle: float
    light_strength: float
    colour_temp: float
    blur: float
    noise: float
    jpeg: int
    glasses: bool
    lower_mask: bool
    hand: bool
    smile: float
    blink: float
    low_light: bool


def identity(world: dict[str, Any], seed: int, uid: int) -> Identity:
    g = stream(seed, f"identity:{uid}")
    tone = int(g.integers(0, len(world["skin_tones"])))
    p = {
        "face_w": g.uniform(0.52, 0.70),
        "face_h": g.uniform(0.70, 0.86),
        "jaw": g.uniform(0.0, 1.0),
        "skin_jitter_b": g.normal(0, 8),
        "skin_jitter_g": g.normal(0, 8),
        "skin_jitter_r": g.normal(0, 8),
        "eye_y": g.uniform(-0.10, 0.02),
        "eye_dx": g.uniform(0.15, 0.24),
        "eye_r": g.uniform(0.035, 0.06),
        "iris": g.uniform(0.0, 1.0),
        "brow_dy": g.uniform(0.06, 0.12),
        "brow_tilt": g.uniform(-0.25, 0.25),
        "brow_w": g.uniform(0.012, 0.03),
        "nose_len": g.uniform(0.10, 0.20),
        "nose_w": g.uniform(0.04, 0.09),
        "mouth_y": g.uniform(0.20, 0.30),
        "mouth_w": g.uniform(0.10, 0.20),
        "mouth_curve": g.uniform(-0.03, 0.04),
        "lip": g.uniform(0.01, 0.03),
        "hair_h": g.uniform(0.10, 0.32),
        "hair_style": float(g.integers(0, 4)),
        "hair_shade": g.uniform(0.0, 1.0),
        "ear": g.uniform(0.0, 1.0),
    }
    texture = g.normal(0, 1, (8, 8))
    k = int(g.integers(0, 7))
    marks = np.column_stack([g.uniform(-0.4, 0.4, k), g.uniform(-0.3, 0.45, k), g.uniform(0.008, 0.02, k)])
    return Identity(uid, tone, p, texture, marks)


def capture_conditions(
    world: dict[str, Any], g: np.random.Generator, device: str, shift: dict[str, Any] | None = None
) -> Capture:
    pose = world["pose"]
    if device == "enrol":
        d = world["enrolment"]
        return Capture(
            "enrol",
            g.normal(0, 2),
            g.normal(0, 1.5),
            g.normal(0, 0.5),
            g.normal(0, 0.5),
            1 + g.normal(0, 0.01),
            g.uniform(*d["exposure"]),
            g.uniform(0, 2 * np.pi),
            0.05,
            0.0,
            g.uniform(*d["blur"]),
            d["noise"],
            int(d["jpeg"][0]),
            False,
            False,
            False,
            0.0,
            0.0,
            False,
        )
    d = dict(world["devices"][device])
    if shift and device == "low" and "low_device_noise" in shift:
        d["noise"] = shift["low_device_noise"]
    occ = world["occlusion"]
    low_light = bool(g.random() < d["low_light"])
    exposure = g.uniform(*d["exposure"]) * (0.45 if low_light else 1.0)
    return Capture(
        device,
        float(np.clip(g.normal(0, pose["yaw_deg"] / 2), -pose["yaw_deg"], pose["yaw_deg"])),
        float(np.clip(g.normal(0, pose["roll_deg"] / 2), -pose["roll_deg"], pose["roll_deg"])),
        g.normal(0, pose["shift_px"]),
        g.normal(0, pose["shift_px"]),
        1 + g.normal(0, pose["scale"]),
        exposure,
        g.uniform(0, 2 * np.pi),
        g.uniform(0.05, 0.45),
        g.normal(0, 0.08),
        g.uniform(*d["blur"]),
        d["noise"] * (1.6 if low_light else 1.0),
        int(g.integers(d["jpeg"][0], d["jpeg"][1] + 1)),
        bool(g.random() < occ["glasses"]),
        bool(g.random() < occ["lower_mask"]),
        bool(g.random() < occ["hand"]),
        g.uniform(-0.02, 0.03),
        float(g.random() < 0.05),
        low_light,
    )


def _skin(world: dict[str, Any], who: Identity) -> np.ndarray:
    base = np.array(world["skin_tones"][who.tone], float)
    return np.clip(base + [who.p["skin_jitter_b"], who.p["skin_jitter_g"], who.p["skin_jitter_r"]], 0, 255)


def draw_face(world: dict[str, Any], who: Identity, c: Capture, smooth_texture: float = 0.0) -> np.ndarray:
    """The face as the light reaches the camera, before optics and sensor: float BGR in [0, 1], 2x size."""
    n = world["image_size"] * world["render_scale"]
    p = who.p
    img = np.full((n, n, 3), 0.0)
    bg = np.array([0.55, 0.57, 0.6]) + 0.05 * np.sin(np.arange(3) + who.uid % 7)
    img[:] = bg
    cx, cy = n / 2, n / 2 + n * 0.04
    unit = n * 0.5
    yaw = np.deg2rad(c.yaw)
    squash = np.cos(yaw)
    off = np.sin(yaw) * 0.25  # face units: features slide towards the turned side

    def pt(x: float, y: float) -> tuple[int, int]:
        # face coordinates in [-1, 1] -> pixels; yaw moves features sideways and compresses them
        return int(round(cx + (x * squash + off * (1 - abs(x))) * unit)), int(round(cy + y * unit))

    skin = _skin(world, who) / 255.0
    hair = np.array([0.08, 0.1, 0.12]) + p["hair_shade"] * np.array([0.25, 0.3, 0.4])
    # hair behind the head
    hw = int(p["face_w"] * unit * squash * 1.08)
    hh = int(p["face_h"] * unit * 1.05)
    cv2.ellipse(img, pt(0, -p["hair_h"] * 0.6), (hw, hh), 0, 180, 360, hair.tolist(), -1, cv2.LINE_AA)
    # ears
    ear = skin * (0.85 + 0.1 * p["ear"])
    for s in (-1, 1):
        cv2.ellipse(
            img,
            pt(s * p["face_w"] * 0.98, -0.02),
            (int(unit * 0.07), int(unit * 0.12)),
            0,
            0,
            360,
            ear.tolist(),
            -1,
            cv2.LINE_AA,
        )
    # face
    cv2.ellipse(
        img,
        pt(0, 0),
        (int(p["face_w"] * unit * squash), int(p["face_h"] * unit)),
        0,
        0,
        360,
        skin.tolist(),
        -1,
        cv2.LINE_AA,
    )
    if p["jaw"] > 0.5:  # squarer jaw
        jw = int(p["face_w"] * unit * squash * 0.8)
        cv2.rectangle(img, (pt(0, 0)[0] - jw, pt(0, 0.35)[1]), (pt(0, 0)[0] + jw, pt(0, 0.6)[1]), skin.tolist(), -1)
    # skin texture: what a mask and a heavy beauty filter lose
    tex = cv2.resize(who.texture, (n, n), interpolation=cv2.INTER_CUBIC)
    if smooth_texture > 0:
        tex = cv2.GaussianBlur(tex, (0, 0), smooth_texture) * 0.3
    face_mask = np.zeros((n, n), np.uint8)
    cv2.ellipse(face_mask, pt(0, 0), (int(p["face_w"] * unit * squash), int(p["face_h"] * unit)), 0, 0, 360, 1, -1)
    img += face_mask[..., None] * tex[..., None] * 0.035
    for mx, my, mr in who.marks:
        if smooth_texture == 0:
            cv2.circle(img, pt(mx, my), max(1, int(mr * unit)), (skin * 0.55).tolist(), -1, cv2.LINE_AA)
    # hairline / fringe
    style = int(p["hair_style"])
    top = -p["face_h"] + p["hair_h"]
    if style == 1:
        cv2.ellipse(
            img,
            pt(0, -p["face_h"] * 0.95),
            (hw, int(p["hair_h"] * unit * 1.6)),
            0,
            0,
            180,
            hair.tolist(),
            -1,
            cv2.LINE_AA,
        )
    elif style == 2:
        pts = np.array(
            [
                pt(-p["face_w"], top),
                pt(p["face_w"] * 0.3, top - 0.15),
                pt(p["face_w"], top - 0.05),
                pt(p["face_w"], -p["face_h"]),
                pt(-p["face_w"], -p["face_h"]),
            ],
            np.int32,
        )
        cv2.fillPoly(img, [pts], hair.tolist(), cv2.LINE_AA)
    else:
        cv2.rectangle(img, pt(-p["face_w"], -p["face_h"] - 0.1), pt(p["face_w"], top - 0.02 * style), hair.tolist(), -1)
    # eyes
    for s in (-1, 1):
        ex, ey = s * p["eye_dx"] * 2, p["eye_y"] * 2
        er = p["eye_r"] * 2 * unit
        open_ = 0.15 if c.blink else 1.0
        cv2.ellipse(
            img,
            pt(ex, ey),
            (int(er * 1.4 * squash), max(1, int(er * 0.8 * open_))),
            0,
            0,
            360,
            (0.92, 0.92, 0.92),
            -1,
            cv2.LINE_AA,
        )
        iris = np.array([0.15, 0.2, 0.25]) + p["iris"] * np.array([0.35, 0.25, 0.05])
        if not c.blink:
            cv2.circle(img, pt(ex, ey), max(1, int(er * 0.6)), iris.tolist(), -1, cv2.LINE_AA)
            cv2.circle(img, pt(ex, ey), max(1, int(er * 0.25)), (0.03, 0.03, 0.03), -1, cv2.LINE_AA)
        # brows
        bx0, by0 = ex - 0.11, ey - p["brow_dy"] * 2 + s * p["brow_tilt"] * 0.05
        bx1, by1 = ex + 0.11, ey - p["brow_dy"] * 2 - s * p["brow_tilt"] * 0.05
        cv2.line(
            img, pt(bx0, by0), pt(bx1, by1), (hair * 0.8).tolist(), max(1, int(p["brow_w"] * 2 * unit)), cv2.LINE_AA
        )
    # nose
    nose = (skin * 0.78).tolist()
    ny = p["eye_y"] * 2 + 0.08
    pts = np.array(
        [pt(0, ny), pt(-p["nose_w"], ny + p["nose_len"] * 2), pt(p["nose_w"], ny + p["nose_len"] * 2)], np.int32
    )
    cv2.polylines(img, [pts], False, nose, max(1, n // 60), cv2.LINE_AA)
    # mouth
    my = p["mouth_y"] * 2 + 0.05
    curve = p["mouth_curve"] + c.smile
    xs = np.linspace(-p["mouth_w"], p["mouth_w"], 9)
    mouth = np.array([pt(x, my - curve * 4 * (1 - (x / p["mouth_w"]) ** 2) * -1) for x in xs], np.int32)
    lipc = (skin * np.array([0.6, 0.55, 0.85])).tolist()
    cv2.polylines(img, [mouth], False, lipc, max(1, int(p["lip"] * 2 * unit)), cv2.LINE_AA)
    # occluders
    if c.glasses:
        for s in (-1, 1):
            cv2.circle(
                img, pt(s * p["eye_dx"] * 2, p["eye_y"] * 2), int(unit * 0.14), (0.05, 0.05, 0.05), 2, cv2.LINE_AA
            )
        cv2.line(img, pt(-0.08, p["eye_y"] * 2), pt(0.08, p["eye_y"] * 2), (0.05, 0.05, 0.05), 2)
    if c.lower_mask:
        cv2.ellipse(
            img,
            pt(0, 0.42),
            (int(p["face_w"] * unit * squash * 0.95), int(unit * 0.38)),
            0,
            0,
            180,
            (0.85, 0.82, 0.75),
            -1,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            img,
            (pt(0, 0)[0] - int(p["face_w"] * unit * squash * 0.95), pt(0, 0.3)[1]),
            (pt(0, 0)[0] + int(p["face_w"] * unit * squash * 0.95), pt(0, 0.45)[1]),
            (0.85, 0.82, 0.75),
            -1,
        )
    if c.hand:
        cv2.ellipse(
            img,
            (int(n * 0.85), int(n * 0.85)),
            (int(n * 0.3), int(n * 0.22)),
            -30,
            0,
            360,
            (skin * 0.95).tolist(),
            -1,
            cv2.LINE_AA,
        )
    return np.clip(img, 0, 1)


def _shade(img: np.ndarray, angle: float, strength: float, depth: bool) -> np.ndarray:
    """Directional light. A live face is a curved surface, so shading follows its shape; paper and screens are flat."""
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n] / n - 0.5
    plane = xx * np.cos(angle) + yy * np.sin(angle)
    if depth:
        r2 = (xx / 0.33) ** 2 + (yy / 0.42) ** 2
        bulge = np.sqrt(np.clip(1 - r2, 0, 1))
        light = 1 + strength * (plane * 1.6 * bulge - (1 - bulge) * 0.25)
    else:
        light = 1 + strength * plane * 0.6
    return img * light[..., None]


def camera(
    world: dict[str, Any],
    scene: np.ndarray,
    c: Capture,
    g: np.random.Generator,
    depth: bool = True,
    warp: float = 0.0,
    sensor_pattern: np.ndarray | None = None,
) -> np.ndarray:
    """Optics and sensor: pose, light, exposure, colour, blur, noise, downsampling, JPEG. Returns uint8 BGR.

    sensor_pattern multiplies the image at sensor resolution: a screen's pixel grid beating against the sensor's
    grid shows up as moire at the resolution the camera samples, not at the resolution of the scene.
    """
    n = scene.shape[0]
    m = cv2.getRotationMatrix2D((n / 2, n / 2), c.roll, c.scale)
    m[:, 2] += [c.dx * 2, c.dy * 2]
    img = cv2.warpAffine(scene, m, (n, n), borderMode=cv2.BORDER_REFLECT)
    if warp:
        src = np.float32([[0, 0], [n, 0], [0, n], [n, n]])
        dst = src + g.uniform(-warp, warp, (4, 2)).astype(np.float32) * n
        img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (n, n), borderMode=cv2.BORDER_REFLECT)
    img = _shade(img, c.light_angle, c.light_strength, depth)
    img = img * c.exposure
    img = img * np.array([1 - c.colour_temp, 1.0, 1 + c.colour_temp])
    if c.blur > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), c.blur * 2)
    size = world["image_size"]
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if sensor_pattern is not None:
        img = img * sensor_pattern[..., None]
    img = img + g.normal(0, c.noise, img.shape)
    out = np.clip(img * 255, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, c.jpeg])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def live(world: dict[str, Any], who: Identity, c: Capture, g: np.random.Generator) -> np.ndarray:
    return camera(world, draw_face(world, who, c), c, g)


def _halftone(img: np.ndarray, period: float) -> np.ndarray:
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    dots = 0.5 + 0.5 * np.cos(2 * np.pi * xx / period) * np.cos(2 * np.pi * yy / period)
    return np.clip(img + (dots[..., None] - 0.5) * 0.22, 0, 1)


def attack(
    world: dict[str, Any],
    kind: str,
    victim: Identity,
    c: Capture,
    g: np.random.Generator,
    shift: dict[str, Any] | None = None,
) -> np.ndarray:
    """A presentation attack against `victim`, seen by a phone with capture conditions `c`."""
    a = world["attacks"][kind]
    if kind == "mask":
        # a worn mask: real 3D shape and light, but no skin texture, dark eye holes and a visible edge
        scene = draw_face(world, victim, c, smooth_texture=a["texture_smoothing"])
        n = scene.shape[0]
        p = victim.p
        unit = n * 0.5
        for s in (-1, 1):
            x = int(n / 2 + s * p["eye_dx"] * 2 * unit * np.cos(np.deg2rad(c.yaw)))
            y = int(n / 2 + n * 0.04 + p["eye_y"] * 2 * unit)
            cv2.circle(scene, (x, y), int(p["eye_r"] * 2 * unit * 1.5), (0.05, 0.05, 0.05), 2, cv2.LINE_AA)
            scene[y - 2 : y + 3, x - 4 : x + 5] *= 1 - a["eye_hole_darkness"]
        cv2.ellipse(
            scene,
            (n // 2, int(n / 2 + n * 0.04)),
            (int(p["face_w"] * unit * 1.02), int(p["face_h"] * unit)),
            0,
            0,
            360,
            (0.9 * a["edge"],) * 3,
            1,
            cv2.LINE_AA,
        )
        return camera(world, scene, c, g, depth=True)
    # the attacker's source: a good frontal photo of the victim (from social media, say)
    src_c = capture_conditions(world, g, "enrol")
    src = draw_face(world, victim, src_c).copy()
    src = _shade(src, src_c.light_angle, 0.2, True)
    if kind == "print":
        lo = 1 - g.uniform(*a["dynamic_range"])
        src = lo / 2 + src * (1 - lo)
        src = _halftone(src, g.uniform(*a["halftone_period"]))
        src = src + g.normal(0, 0.015, src.shape)  # paper grain
        return camera(world, np.clip(src, 0, 1), c, g, depth=False, warp=a["warp"])
    # replay on a screen: gamma and colour of an emissive display, glare, and the moire its pixel grid makes on
    # the sensor (a beat pattern of a few sensor pixels, at a random angle)
    n = src.shape[0]
    amp_range = (shift or {}).get("replay_moire_amplitude", a["moire_amplitude"])
    amp = g.uniform(*amp_range)
    period = g.uniform(*a["moire_period"])
    ang = g.uniform(0, np.pi)
    size = world["image_size"]
    sy, sx = np.mgrid[0:size, 0:size]
    moire = 1 + amp * np.cos(2 * np.pi * (sx * np.cos(ang) + sy * np.sin(ang)) / period)
    scr = np.clip(src, 0, 1) ** g.uniform(0.75, 0.9)
    scr = scr * np.array([1 + a["blue_cast"], 1.0, 1 - a["blue_cast"] / 2])
    if g.random() < a["glare"]:
        yy, xx = np.mgrid[0:n, 0:n]
        gx, gy = g.uniform(0.2, 0.8, 2) * n
        glare = np.exp(-(((xx - gx) / (n * 0.12)) ** 2 + ((yy - gy) / (n * 0.08)) ** 2))
        scr = scr + glare[..., None] * 0.3
    return camera(world, np.clip(scr, 0, 1.3), c, g, depth=False, warp=0.02, sensor_pattern=moire)


def device_for(world: dict[str, Any], g: np.random.Generator) -> str:
    names = list(world["devices"])
    shares = np.array([world["devices"][k]["share"] for k in names])
    return str(names[int(g.choice(len(names), p=shares / shares.sum()))])
