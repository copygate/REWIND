"""A batch is built on the device the model is on.

Every tensor `util.batch_for` built used to be built on the CPU, whatever device the model was on. On `--device cpu`
that is invisible, which is why nothing caught it; on `--device cuda:0`, the command README.md documents, the first
batch of the first epoch is a CPU tensor against CUDA weights and torch raises `Expected all tensors to be on the
same device`. The GPU path was never run against this repository, so the documented command was broken from the
commit that wrote it and no test noticed.

The model is put on the `meta` device, which needs no accelerator and no memory, so the check runs in the suite that
has no GPU. A meta parameter's device is not `cpu`, and a batch built on the CPU is therefore visible as a mismatch
rather than as a coincidence.
"""
import json

import numpy as np
import torch

from utils import util
from utils.engine import build_model


def a_config():
    settings = json.load(open("config/PEMS08.json"))
    settings.update(dict(num_nodes=6, layers=1, hidden_dimension=8, input_dim=1))
    return settings


def a_split(window_count=8, steps=3000):
    raw = np.full((steps, 6), 100.0)
    # origins past one lag of history: the week-earlier window has to fit inside the array
    return ({"x": np.zeros((window_count, 12, 6, 1)), "y": np.zeros((window_count, 12, 6, 1)),
             "index": np.arange(window_count) + 2100}, raw)


def test_every_tensor_in_a_batch_is_on_the_model_device():
    for arm in ("base", "rewind"):
        model = build_model(a_config(), arm).to(torch.device("meta"))
        model_device = next(model.parameters()).device
        split, raw = a_split()
        scaler = util.StandardScaler(100.0, 20.0)
        inputs, targets, slots, extra_inputs = util.batch_for(
            model, split, np.arange(len(split["index"])), raw, scaler, a_config())
        tensors = {"x": inputs, "y": targets, "slot": slots, **extra_inputs}
        for name, tensor in tensors.items():
            assert tensor.device == model_device, (
                f"{arm}: {name} is on {tensor.device} and the model is on {model_device}. A batch built on another "
                f"device is a crash on cuda:0 and invisible on cpu.")


def test_the_explicit_device_argument_is_honoured():
    split, raw = a_split()
    model = build_model(a_config(), "rewind").to(torch.device("meta"))
    scaler = util.StandardScaler(100.0, 20.0)
    inputs, targets, _, _ = util.batch_for(model, split, np.arange(4), raw, scaler, a_config(),
                                           device=torch.device("meta"))
    assert inputs.device.type == "meta" and targets.device.type == "meta"
