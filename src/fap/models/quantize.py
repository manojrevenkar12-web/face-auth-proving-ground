"""Post-training int8 quantization for the phone, and the cost measures a release is budgeted on.

Static quantization (FX graph mode, QNNPACK, the ARM mobile backend) calibrated on a few hundred live
captures. MACs and weight bytes are deterministic and are what the budget gates on; latency is measured on
the machine that runs the study and reported, never gated, because it depends on that machine.
"""

from __future__ import annotations

import copy
import io
import time
import warnings

import numpy as np
import torch
from torch import nn

from fap.models.nets import to_tensor


def int8(model: nn.Module, calib_uint8: np.ndarray, engine: str = "qnnpack") -> nn.Module:
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    torch.backends.quantized.engine = engine
    m = copy.deepcopy(model).eval()
    example = (to_tensor(calib_uint8[:2]),)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepared = prepare_fx(m, get_default_qconfig_mapping(engine), example)
        with torch.no_grad():
            for i in range(0, len(calib_uint8), 128):
                prepared(to_tensor(calib_uint8[i : i + 128]))
        return convert_fx(prepared)


def weight_bytes(model: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def latency_ms(model: nn.Module, size: int, runs: int = 60) -> float:
    """Median single-image latency on one CPU thread."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    x = torch.zeros(1, 3, size, size)
    times = []
    with torch.no_grad():
        for _ in range(8):
            model(x)
        for _ in range(runs):
            t = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t)
    torch.set_num_threads(threads)
    return float(np.median(times) * 1000)
