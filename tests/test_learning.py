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
from conftest import LAG, N, S, T, planted, show

import pre_process_data
import train as train_module

REPEAT = (0, 1, 2)


def _dataset(tmp_path):
    """A raw array, an adjacency, the three split files and a config: exactly what a real run consumes."""
    raw = planted()
    folder = tmp_path / "PEMS08"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "PEMS08.npz", data=raw[:, :, None].astype(np.float32))
    g = torch.Generator().manual_seed(0)
    a = (torch.rand(N, N, generator=g) > 0.6).float()
    a = ((a + a.T) > 0).float(); a.fill_diagonal_(0.0)
    adj = tmp_path / "adj_O8.pkl"
    import pickle
    with open(adj, "wb") as f:
        pickle.dump([None, None, a.numpy()], f)
    pre_process_data.main(["--dataset", "PEMS08", "--data", str(folder), "--adjacency", str(adj)])
    cfg = json.load(open("config/PEMS08.json"))
    cfg.update(dict(dataset_class="PEMS08", data=str(folder), **{"adjacency matrix": str(adj)},
                    num_nodes=N, layers=1, hidden_dimension=8, batch_size=32, max_epoch=8, N_t=S, lag=LAG,
                    input_length=T, output_dim=T, learning_rate=3e-3, weight_decay=1e-4,
                    lr_decay_milestones=[5, 8], learning_rate_decay=0.5, seed=0, save=str(tmp_path / "save"),
                    regformer_warmup=4, regformer_ramp=2, regformer_l2=0.05, regformer_decision_weight=1.0))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return str(path), raw


def _train(cfg_path, arm, **overrides):
    if overrides:
        cfg = json.load(open(cfg_path)); cfg.update(overrides); open(cfg_path, "w").write(json.dumps(cfg))
    torch.manual_seed(0); np.random.seed(0)
    train_module.main(["--config_path", cfg_path, "--arm", arm, "--device", "cpu"])
    save = json.load(open(cfg_path))["save"]
    runs = sorted(os.path.join(save, d) for d in os.listdir(save) if d.startswith(arm + "-s"))
    return runs[-1]


def _weights(run_dir, raw):
    z = np.load(os.path.join(run_dir, "preds_best.npz"))
    return z["weight"]


def test_the_shipped_configuration_separates_repeats_and_does_not_saturate(tmp_path):
    cfg, raw = _dataset(tmp_path)
    base = _train(cfg, "base")
    arm = _train(cfg, "regformer")
    w = _weights(arm, raw)
    repeat_w = float(w[:, :, list(REPEAT)].mean())
    other_w = float(w[:, :, [j for j in range(N) if j not in REPEAT]].mean())
    m_arm = json.load(open(os.path.join(arm, "metrics.json")))["test_at_best"]["mae"]
    m_base = json.load(open(os.path.join(base, "metrics.json")))["test_at_best"]["mae"]
    show("shipped configuration", weight_on_repeating=round(repeat_w, 3), weight_on_ordinary=round(other_w, 3),
         regformer_test_mae=round(m_arm, 2), base_test_mae=round(m_base, 2))
    assert repeat_w > other_w + 0.1, "the gate did not learn where the repetition is"
    assert other_w < 0.9, "the gate saturated on the sensors that do not repeat"
    assert m_arm < m_base, "ReGFormer did not beat the backbone it was trained with"


def test_without_the_decision_term_and_warmup_the_gate_is_less_selective(tmp_path):
    cfg, raw = _dataset(tmp_path)
    shipped = _train(cfg, "regformer")
    bare = _train(cfg, "regformer", regformer_warmup=0, regformer_ramp=0, regformer_decision_weight=0.0)
    other = [j for j in range(N) if j not in REPEAT]
    w_ship = float(_weights(shipped, raw)[:, :, other].mean())
    w_bare = float(_weights(bare, raw)[:, :, other].mean())
    show("ablation", ordinary_weight_shipped=round(w_ship, 3), ordinary_weight_without_decision=round(w_bare, 3),
         gap=round(w_bare - w_ship, 3))
    assert w_bare - w_ship > 0.1, ("the ablation no longer reproduces the saturation this design was built to fix; "
                                   "re-measure DESIGN.md section 5 rather than deleting this test")
