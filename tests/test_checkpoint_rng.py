"""A checkpoint carries the whole RNG, not only the CPU half.

`torch.get_rng_state()` is the CPU generator. A run on `--device cuda:0` also draws its dropout masks from the CUDA
generators, so a checkpoint that restores only the CPU state resumes with a fresh CUDA generator: the resumed run
draws different masks, and nothing in its log says the number changed meaning. The repository's durability rule is
"a lost session resumes the same run", and the 2 January plan leans on it hard — two runs per twelve-hour session,
every run resumable from Drive — so the rule has to hold on the device the runs actually use.

This test writes one real checkpoint through the shipped entry point and reads it back. On a CPU machine the value
is None and the assertion is that the key is there at all, which is the half that can regress.
"""
import os

import torch

from utils import artifacts
from test_learning import synthetic_dataset
import main as train_module


def a_smoke_run(tmp_path):
    config_path, _ = synthetic_dataset(tmp_path)
    train_module.main(["--config_path", config_path, "--arm", "rewind", "--device", "cpu", "--smoke"])
    save = os.path.join(str(tmp_path), "save")
    run = sorted(os.path.join(save, d) for d in os.listdir(save))[-1]
    return torch.load(os.path.join(run, "checkpoints", "last.pt"), map_location="cpu", weights_only=False)


def test_the_checkpoint_records_the_cuda_generator_state(tmp_path):
    checkpoint = a_smoke_run(tmp_path)
    assert "cuda_rng" in checkpoint, (
        "the checkpoint records torch_rng and np_rng but not the CUDA generators, so a resumed GPU run would draw "
        "different dropout masks and its number would not be the number of the run it resumed")
    assert checkpoint["cuda_rng"] is None or isinstance(checkpoint["cuda_rng"], list)


def test_restoring_a_missing_cuda_state_is_a_no_op():
    assert artifacts.restore_cuda_rng_state(None) is False


def test_the_cpu_generators_round_trip():
    torch.manual_seed(3)
    before = torch.get_rng_state()
    after_one_draw = torch.rand(4)
    torch.set_rng_state(before)
    assert torch.equal(torch.rand(4), after_one_draw), "the CPU generator did not round trip, so the test proves nothing"
