"""Small networks sized for a phone: a face embedder and a presentation-attack classifier.

Both use depthwise-separable blocks (MobileNet style). The embedder ends in a global depthwise convolution,
which keeps where a feature was on the face instead of averaging it away. `width` scales every layer.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _block(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


def _trunk(width: float) -> tuple[nn.Sequential, int]:
    ch = [max(8, int(c * width)) for c in (16, 32, 48, 64, 96, 128)]
    layers = [nn.Conv2d(3, ch[0], 3, 2, 1, bias=False), nn.BatchNorm2d(ch[0]), nn.ReLU(inplace=True)]
    layers += [
        _block(ch[0], ch[1], 1),
        _block(ch[1], ch[2], 2),
        _block(ch[2], ch[3], 1),
        _block(ch[3], ch[4], 2),
        _block(ch[4], ch[5], 1),
    ]
    return nn.Sequential(*layers), ch[5]


class Embedder(nn.Module):
    def __init__(self, width: float = 1.0, dim: int = 128, size: int = 56):
        super().__init__()
        self.trunk, c = _trunk(width)
        s = size // 8
        self.gdc = nn.Sequential(nn.Conv2d(c, c, s, groups=c, bias=False), nn.BatchNorm2d(c))
        self.fc = nn.Linear(c, dim, bias=False)
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gdc(self.trunk(x)).flatten(1)
        return self.bn(self.fc(h))


class PadNet(nn.Module):
    """Live, print or replay. The attack score is 1 - p(live).

    forward returns (logits, pooled features): the features feed the novelty monitor, and returning both from
    one graph keeps them available after int8 conversion.
    """

    def __init__(self, width: float = 0.75, classes: int = 3):
        super().__init__()
        self.trunk, c = _trunk(width)
        self.head = nn.Linear(c, classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = F.adaptive_avg_pool2d(self.trunk(x), 1).flatten(1)
        return self.head(f), f


class MarginHead(nn.Module):
    """Additive angular margin (ArcFace): logit = s * cos(theta + m) for the true class, s * cos(theta) otherwise.

    m = 0 is a normalised softmax. Too large a margin with few images per identity is a known failure: the
    target angle cannot get small enough, gradients push every class apart at once, and training stalls.
    """

    def __init__(self, dim: int, classes: int, s: float = 30.0, m: float = 0.3):
        super().__init__()
        self.w = nn.Parameter(torch.randn(classes, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, emb: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cos = F.linear(F.normalize(emb), F.normalize(self.w)).clamp(-1 + 1e-7, 1 - 1e-7)
        if self.m == 0:
            return self.s * cos
        theta = torch.acos(cos)
        target = torch.cos(theta + self.m)
        # past pi - m the margin would make the target logit increase again; fall back to a linear penalty
        target = torch.where(theta + self.m < torch.pi, target, cos - self.m * torch.sin(torch.tensor(self.m)))
        onehot = F.one_hot(y, cos.shape[1]).bool()
        return self.s * torch.where(onehot, target, cos)


def to_tensor(x_uint8_bgr) -> torch.Tensor:
    """uint8 BGR [n, h, w, 3] -> float [n, 3, h, w] in [-1, 1]."""
    t = torch.from_numpy(x_uint8_bgr).permute(0, 3, 1, 2).float()
    return t / 127.5 - 1.0


def macs(model: nn.Module, size: int) -> int:
    """Multiply-accumulates for one image, counted from conv and linear layer shapes."""
    total = 0
    hooks = []

    def conv_hook(m: nn.Conv2d, _i, o):
        nonlocal total
        k = m.kernel_size[0] * m.kernel_size[1]
        total += int(o.numel() // o.shape[0] * k * m.in_channels // m.groups)

    def lin_hook(m: nn.Linear, _i, _o):
        nonlocal total
        total += m.in_features * m.out_features

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    model.train(was)
    for h in hooks:
        h.remove()
    return total
