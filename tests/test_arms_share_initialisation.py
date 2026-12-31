"""The two arms share their backbone initialisation at one seed, and only the gate is new.

The run plan's seed arithmetic rests on this: it analyses `rewind` against `base` and against `rewind_blind` at
matched seeds, and a matched seed is only worth anything if the arms start from the same weights. `build_model`
constructs the backbone first and wraps it afterwards, so the same seed gives the same backbone; the gate's own
parameters are the only difference.

The second half matters as much as the first, and docs/DESIGN.md states it: the gate's construction draws from the
global RNG, so the two runs draw different dropout masks from the first forward pass onward. The arms are correlated
at the start and diverge, which is why the plan measures the correlation instead of assuming it. This test pins the
half that is a property of the code, so a reordering of `build_model` cannot quietly take the pairing away.
"""
import json

import torch

from utils.engine import build_model


def a_config():
    settings = json.load(open("config/PEMS08.json"))
    settings.update(dict(num_nodes=170))
    return settings


def test_the_backbone_is_identical_across_arms_at_one_seed():
    config = a_config()
    torch.manual_seed(1)
    base = build_model(config, "base")
    torch.manual_seed(1)
    arm = build_model(config, "rewind")
    base_state = base.state_dict()
    arm_state = arm.backbone.state_dict()
    assert set(base_state) == set(arm_state), "the two arms do not even have the same backbone keys"
    differing = [key for key in base_state if not torch.equal(base_state[key], arm_state[key])]
    assert not differing, f"the backbone differs between arms at one seed: {differing[:5]}"


def test_the_gate_is_the_only_extra_and_it_is_the_size_the_paper_claims():
    config = a_config()
    torch.manual_seed(1)
    base = build_model(config, "base")
    torch.manual_seed(1)
    arm = build_model(config, "rewind")
    backbone_parameters = sum(p.numel() for p in base.parameters())
    total_parameters = sum(p.numel() for p in arm.parameters())
    assert backbone_parameters == 486_286, backbone_parameters
    assert arm.mechanism_parameter_count() == 392, arm.mechanism_parameter_count()
    assert total_parameters - backbone_parameters == 392, total_parameters - backbone_parameters


def test_the_rng_state_diverges_between_arms_at_one_seed():
    """The other half, stated as a test: after construction the two arms are not on the same RNG stream."""
    config = a_config()
    torch.manual_seed(1)
    build_model(config, "base")
    base_after = torch.get_rng_state()
    torch.manual_seed(1)
    build_model(config, "rewind")
    arm_after = torch.get_rng_state()
    assert not torch.equal(base_after, arm_after), (
        "the arms left the RNG in the same state, so the gate drew nothing: either the gate has no parameters or the "
        "construction order changed, and docs/DESIGN.md's account of why the arms are not paired would be wrong")
