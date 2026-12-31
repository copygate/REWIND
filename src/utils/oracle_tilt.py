"""The oracle test for input-modulated temporal graphs: an upper bound, measured before anything is trained.

    python src/utils/oracle_tilt.py --config_path config/PEMS08.json --run save/base-s1-... --split val

What it answers. The design in `docs/DESIGN-temporal-modulation.md` proposes tilting the temporal graph's logits by a
bounded, input-conditioned term. Before training such a term, this measures the best any tilt of that shape could do
*with the target in hand*: for every window it searches a grid of (direction, strength) tilts and keeps the one that
minimises that window's error. An oracle with the target in hand cannot be beaten by a learned function of the same
input, so if the oracle's gain is small, the mechanism is dead before it costs a GPU hour.

What it is not. It is a screen, not a theorem: the directions are a fixed, interpretable basis (recency kernels and two
extremes), so a learned pair of 12-vectors could in principle find a direction this grid does not contain. That is why
the report prints the best direction and strength per window: if the chosen directions are spread evenly and the
strength is noise, a learned version has nothing stable to learn.

It refuses to run without a trained checkpoint. An oracle reported against an untrained model measures the model's
garbage, not the calendar's blind spot.
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

if __package__ in (None, ""):            # run as a script: put src/ on the path so the package imports resolve
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from utils import util
from utils.engine import build_model
from main import load_split, score


def tilt_directions(n_steps, taus=(0.5, 1.0, 2.0, 4.0, 8.0)):
    """A small basis of (n_steps, n_steps) tilts: recency kernels at several time constants, plus two extremes.

    A positive strength on a recency kernel biases each target step toward the most recent sources; a negative one
    biases it toward the oldest. These are the directions a one-scalar, input-conditioned tilt would plausibly want:
    "the road is congested, so the smooth recent past matters more".
    """
    directions = {}
    step_offsets = np.arange(n_steps)[:, None] - np.arange(n_steps)[None, :]          # source minus target
    for time_constant in taus:
        directions[f"recency_tau{time_constant:g}"] = np.exp(-np.abs(step_offsets) / time_constant).astype(np.float32)
    directions["uniform"] = np.ones((n_steps, n_steps), dtype=np.float32)
    directions["last_step_only"] = (step_offsets == -1).astype(np.float32)
    return directions


def find_temporal_graphs(model):
    """Every TemporalGraph module in the model, found by name so nothing in the backbone has to know about this."""
    from module.temporal_block import TemporalGraph
    return [m for m in model.modules() if isinstance(m, TemporalGraph)]


class Tilt:
    """Applies `gain[b, n] * direction[t, s]` to every temporal graph's logits for the next forward pass only.

    The backbone is not edited: each graph's `logits` is wrapped once, and the tilt is read from an attribute that is
    set before a forward pass and cleared after. That keeps the vendored file byte-identical to its pin, which is the
    whole reason the pin is worth having.
    """

    def __init__(self, model):
        self.modules = find_temporal_graphs(model)
        self._original_logits = []
        for module in self.modules:
            self._original_logits.append(module.logits)
            module.logits = self._wrap(module.logits, module)
        self.direction = None
        self.gain = None

    @staticmethod
    def _wrap(original, module):
        def logits(slot, *a, **k):
            out = original(slot, *a, **k)
            direction, gain = getattr(module, "_tilt", (None, None))
            if direction is None:
                return out
            return out + gain[:, :, None, None] * direction[None, None, :, :]
        return logits

    def set(self, direction, gain):
        for module in self.modules:
            module._tilt = (direction, gain)

    def clear(self):
        for module in self.modules:
            module._tilt = (None, None)


@torch.no_grad()
def per_window_mae(model, tilt, split, raw, scaler, config, direction, strength, device="cpu"):
    """MAE per (window, horizon-block) for one tilt applied to the whole split: (n,) over windows."""
    batch_size = int(config["batch_size"])
    adjacency = torch.as_tensor(config["_adjacency"], dtype=torch.float32)
    per_window_errors = []
    for start in range(0, len(split["index"]), batch_size):
        batch_indices = np.arange(start, min(start + batch_size, len(split["index"])))
        inputs, targets, slots, extra_inputs = util.batch_for(model, split, batch_indices, raw, scaler, config)
        tilt.set(direction, torch.full((len(batch_indices), int(config["num_nodes"])), float(strength)))
        prediction = model(inputs, slot=slots, adjacency=adjacency, **extra_inputs)
        tilt.clear()
        absolute_error = (prediction - targets).abs()
        scored_mask = (targets != 0)
        per_window_errors.append((absolute_error * scored_mask).sum(dim=(1, 2)).numpy() / np.maximum(scored_mask.sum(dim=(1, 2)).numpy(), 1))
    return np.concatenate(per_window_errors)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", default="config/PEMS08.json")
    parser.add_argument("--run", required=True, help="a finished run directory holding checkpoint_best.pt")
    parser.add_argument("--split", default="val")
    parser.add_argument("--strengths", default="-2,-1.5,-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1,1.5,2")
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    checkpoint_path = os.path.join(args.run, "checkpoint_best.pt")
    if not os.path.exists(checkpoint_path):
        raise SystemExit(f"no checkpoint at {checkpoint_path}: the oracle measures a trained model's blind spot, and there is no "
                         f"trained model to measure. Refusing to report a number without one.")
    config = json.load(open(args.config_path))
    run_config = json.load(open(os.path.join(args.run, "config.json")))
    config["arm"] = run_config.get("arm", "base")
    if config["arm"] != "base":
        raise SystemExit(f"the oracle is about the backbone, and {args.run} is the {config['arm']!r} arm")
    config["num_nodes"] = int(np.load(os.path.join(config["data"], f"{config['dataset_class']}.npz"))["data"].shape[1])

    raw_array = np.load(os.path.join(config["data"], f"{config['dataset_class']}.npz"))["data"][:, :, 0].astype(np.float64)
    scaler = util.StandardScaler(*[json.load(open(os.path.join(config["data"], "scaler.json")))[k] for k in ("mean", "std")])
    config["_adjacency"] = np.asarray(pickle.load(open(config["adjacency matrix"], "rb"))[2], dtype=np.float32)
    model = build_model(config, "base")
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=False))
    model.eval()
    split = load_split(config["data"], args.split)

    tilt = Tilt(model)
    baseline_mae = per_window_mae(model, tilt, split, raw_array, scaler, config,
                          torch.zeros(config["input_length"], config["input_length"]), 0.0, args.device)
    strength_grid = [float(s) for s in args.strengths.split(",")]
    best_mae = np.full(len(split["index"]), np.inf)
    best_direction = np.empty(len(split["index"]), dtype=object)
    best_strength = np.zeros(len(split["index"]))
    per_direction = {}
    started_at = time.time()
    for direction_name, direction_matrix in tilt_directions(config["input_length"]).items():
        direction_matrix = torch.as_tensor(direction_matrix)
        mean_by_strength = []
        for strength_value in strength_grid:
            per_window_errors = per_window_mae(model, tilt, split, raw_array, scaler, config, direction_matrix, strength_value, args.device)
            mean_by_strength.append(float(per_window_errors.mean()))
            improved = per_window_errors < best_mae
            best_mae[improved] = per_window_errors[improved]
            best_direction[improved] = direction_name
            best_strength[improved] = strength_value
        per_direction[direction_name] = {"by_strength": dict(zip([str(s) for s in strength_grid], [round(v, 4) for v in mean_by_strength])),
                               "best": round(min(mean_by_strength), 4)}
        print(f"{direction_name:<20} best strength MAE {min(mean_by_strength):.4f} | at {strength_grid[int(np.argmin(mean_by_strength))]:+.2f}", flush=True)

    gain = baseline_mae - best_mae
    day_block_index = util.day_blocks(np.asarray(split["index"]) - config["input_length"], config["output_dim"])
    interval = util.paired_bootstrap(baseline_mae, best_mae, np.ones(len(baseline_mae), bool), day_block_index)
    report_body = {
        "run": args.run, "split": args.split, "windows": int(len(baseline_mae)), "dataset": config["dataset_class"],
        "base_mae": round(float(baseline_mae.mean()), 4), "oracle_mae": round(float(best_mae.mean()), 4),
        "oracle_gain": round(float(gain.mean()), 4),
        # the bootstrap returns best minus base; the gain is base minus best, so the interval flips
        "oracle_gain_interval": [round(-interval["hi"], 4), round(-interval["lo"], 4)],
        "windows_improved_share": round(float((gain > 1e-9).mean()), 4),
        "chosen_direction_counts": {str(k): int((best_direction == k).sum()) for k in sorted(set(best_direction.tolist()))},
        "chosen_strength_mean": round(float(best_strength.mean()), 4),
        "per_direction": per_direction, "grid": strength_grid,
        "verdict": ("DEAD: no tilt of this shape reaches 0.10 MAE with the target in hand"
                    if gain.mean() < 0.10 else
                    "ALIVE: the family has room; build it and run the falsifier"
                    if gain.mean() >= 0.15 else
                    "BORDERLINE: between 0.10 and 0.15; a decision, not a measurement"),
        "seconds": round(time.time() - started_at, 1),
    }
    out_path = args.out or os.path.join(args.run, f"oracle_tilt_{args.split}.json")
    open(out_path, "w").write(json.dumps(report_body, indent=1))
    print(json.dumps({k: report_body[k] for k in ("base_mae", "oracle_mae", "oracle_gain", "oracle_gain_interval",
                                             "windows_improved_share", "verdict", "seconds")}, indent=1))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
