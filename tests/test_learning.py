"""The permanent version of the smoke test that caught the saturation, run through the shipped entry points.

The first build trained the gate only through the blend. On this fixture it saturated at weight 1 on every sensor
within a few epochs: the backbone was worse than the lagged value early, the gate opened, the backbone's gradient was
scaled by (1 - w) and stalled, and tanh at saturation had no gradient left to pull the gate back. The fix was the
gate's own decision objective plus a warmup.

The guard: with the shipped configuration the gate must separate the sensors that repeat from the ones that do not,
must not saturate on the ones that do not, and must beat the backbone it was trained with. The canary: without the
decision term and without the warmup the same fixture must end up less selective. If the canary stops reproducing,
DESIGN.md section 5 is stale and should be re-measured rather than the test deleted.
"""
import json
import os

import numpy as np
import torch
from conftest import LAG, N, S, T, planted_array, show

from utils import pre_process_data
import main as train_module

REPEAT = (0, 1, 2)


def synthetic_dataset(tmp_path):
    """A raw array, an adjacency, the three split files and a config: exactly what a real run consumes."""
    array = planted_array()
    dataset_folder = tmp_path / "PEMS08"
    dataset_folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dataset_folder / "PEMS08.npz", data=array[:, :, None].astype(np.float32))
    generator = torch.Generator().manual_seed(0)
    adjacency = (torch.rand(N, N, generator=generator) > 0.6).float()
    adjacency = ((adjacency + adjacency.T) > 0).float(); adjacency.fill_diagonal_(0.0)
    adjacency_path = tmp_path / "adj_O8.pkl"
    import pickle
    with open(adjacency_path, "wb") as file_handle:
        pickle.dump([None, None, adjacency.numpy()], file_handle)
    pre_process_data.main(["--dataset", "PEMS08", "--data", str(dataset_folder), "--adjacency", str(adjacency_path)])
    config = json.load(open("config/PEMS08.json"))
    config.update(dict(dataset_class="PEMS08", data=str(dataset_folder), **{"adjacency matrix": str(adjacency_path)},
                    num_nodes=N, layers=1, hidden_dimension=8, batch_size=32, max_epoch=8, N_t=S, lag=LAG,
                    input_length=T, output_dim=T, learning_rate=3e-3, weight_decay=1e-4,
                    lr_decay_milestones=[5, 8], learning_rate_decay=0.5, seed=0, save=str(tmp_path / "save"),
                    rewind_warmup=4, rewind_ramp=2, rewind_l2=0.05, rewind_decision_weight=1.0))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    return str(config_path), array


def train_arm(config_path, arm, **overrides):
    if overrides:
        config = json.load(open(config_path)); config.update(overrides); open(config_path, "w").write(json.dumps(config))
    torch.manual_seed(0); np.random.seed(0)
    train_module.main(["--config_path", config_path, "--arm", arm, "--device", "cpu"])
    save_directory = json.load(open(config_path))["save"]
    run_directories = sorted(os.path.join(save_directory, d) for d in os.listdir(save_directory) if d.startswith(arm + "-s"))
    return run_directories[-1]


def saved_gate_weights(run_dir, raw):
    prediction_file = np.load(os.path.join(run_dir, "preds_best.npz"))
    return prediction_file["weight"]


def test_the_shipped_configuration_separates_repeats_and_does_not_saturate(tmp_path):
    config_path, array = synthetic_dataset(tmp_path)
    base_run = train_arm(config_path, "base")
    arm_run = train_arm(config_path, "rewind")
    weights = saved_gate_weights(arm_run, array)
    weight_on_repeating = float(weights[:, :, list(REPEAT)].mean())
    weight_on_ordinary = float(weights[:, :, [j for j in range(N) if j not in REPEAT]].mean())
    arm_mae = json.load(open(os.path.join(arm_run, "metrics.json")))["test_at_best"]["mae"]
    base_mae = json.load(open(os.path.join(base_run, "metrics.json")))["test_at_best"]["mae"]
    show("shipped configuration", weight_on_repeating=round(weight_on_repeating, 3), weight_on_ordinary=round(weight_on_ordinary, 3),
         rewind_test_mae=round(arm_mae, 2), base_test_mae=round(base_mae, 2))
    assert weight_on_repeating > weight_on_ordinary + 0.1, "the gate did not learn where the repetition is"
    assert weight_on_ordinary < 0.9, "the gate saturated on the sensors that do not repeat"
    assert arm_mae < base_mae, "REWIND did not beat the backbone it was trained with"


def test_without_the_decision_term_and_warmup_the_gate_is_less_selective(tmp_path):
    config_path, array = synthetic_dataset(tmp_path)
    shipped_run = train_arm(config_path, "rewind")
    bare_run = train_arm(config_path, "rewind", rewind_warmup=0, rewind_ramp=0, rewind_decision_weight=0.0)
    ordinary_sensors = [j for j in range(N) if j not in REPEAT]
    shipped_weight = float(saved_gate_weights(shipped_run, array)[:, :, ordinary_sensors].mean())
    bare_weight = float(saved_gate_weights(bare_run, array)[:, :, ordinary_sensors].mean())
    show("ablation", ordinary_weight_shipped=round(shipped_weight, 3), ordinary_weight_without_decision=round(bare_weight, 3),
         gap=round(bare_weight - shipped_weight, 3))
    assert bare_weight - shipped_weight > 0.1, ("the ablation no longer reproduces the saturation this design was built to fix; "
                                   "re-measure DESIGN.md section 5 rather than deleting this test")
