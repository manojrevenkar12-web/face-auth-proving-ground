"""Training runs end to end on a tiny world and learns something."""

import copy
import shutil

import numpy as np
import torch

from fap import config
from fap.models import train
from fap.models.nets import Embedder, MarginHead, macs

from .conftest import ROOT


def tiny(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    cfg = config.load(tmp_path)
    w = copy.deepcopy(cfg.world)
    w["splits"]["dev"]["identities"] = {"train": 24, "calib": 6, "test": 6}
    w["captures"]["train_per_identity"] = 6
    t = copy.deepcopy(cfg.train)
    t["base"].update(epochs=3, batch=32, lr=0.05)
    t["pad"].update(epochs=2, batch=32)
    return config.Config(w, t, cfg.policy, cfg.lab, tmp_path)


def test_embedder_and_pad_train_and_save(tmp_path):
    torch.set_num_threads(1)
    cfg = tiny(tmp_path)
    m, card = train.train_embedder(cfg, "arcface", log=lambda s: None)
    assert card["loss_curve"][-1] < card["loss_curve"][0]
    assert card["train_identities"] == 24
    train.save(tmp_path, m, card)
    back = train.load_embedder(cfg, "arcface")
    x = np.zeros((2, 56, 56, 3), np.uint8)
    assert np.allclose(train.embed(m, x), train.embed(back, x), atol=1e-6)
    _, pcard = train.train_pad(cfg, log=lambda s: None)
    assert pcard["class_counts"][0] > 0 and all(c > 0 for c in pcard["class_counts"])


def test_margin_zero_is_normalised_softmax_and_margin_lowers_target_logit():
    torch.manual_seed(0)
    emb, y = torch.randn(8, 16), torch.arange(8) % 4
    plain = MarginHead(16, 4, s=10, m=0.0)
    arc = MarginHead(16, 4, s=10, m=0.3)
    arc.w = plain.w
    a, b = plain(emb, y), arc(emb, y)
    rows = torch.arange(8)
    assert torch.all(b[rows, y] < a[rows, y])
    mask = torch.ones_like(a, dtype=torch.bool)
    mask[rows, y] = False
    assert torch.allclose(a[mask], b[mask])


def test_wider_networks_cost_more():
    assert macs(Embedder(1.5), 56) > macs(Embedder(1.0), 56) > 0
