"""The oracle test for input-modulated temporal graphs: an upper bound, measured before anything is trained.

    python oracle_tilt.py --config_path config/PEMS08.json --run save/base-s1-... --split val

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
import time

import numpy as np
import torch

import util
from engine import build_model
from train import load_split, score


def directions(n_steps, taus=(0.5, 1.0, 2.0, 4.0, 8.0)):
    """A small basis of (n_steps, n_steps) tilts: recency kernels at several time constants, plus two extremes.

    A positive strength on a recency kernel biases each target step toward the most recent sources; a negative one
    biases it toward the oldest. These are the directions a one-scalar, input-conditioned tilt would plausibly want:
    "the road is congested, so the smooth recent past matters more".
    """
    out = {}
    lag = np.arange(n_steps)[:, None] - np.arange(n_steps)[None, :]          # source minus target
    for tau in taus:
        out[f"recency_tau{tau:g}"] = np.exp(-np.abs(lag) / tau).astype(np.float32)
    out["uniform"] = np.ones((n_steps, n_steps), dtype=np.float32)
    out["last_step_only"] = (lag == -1).astype(np.float32)
    return out


def temporal_graphs(model):
    """Every TemporalGraph module in the model, found by name so nothing in the backbone has to know about this."""
    from model.temporal_block import TemporalGraph
    return [m for m in model.modules() if isinstance(m, TemporalGraph)]


class Tilt:
    """Applies `gain[b, n] * direction[t, s]` to every temporal graph's logits for the next forward pass only.

    The backbone is not edited: each graph's `logits` is wrapped once, and the tilt is read from an attribute that is
    set before a forward pass and cleared after. That keeps the vendored file byte-identical to its pin, which is the
    whole reason the pin is worth having.
    """

    def __init__(self, model):
        self.modules = temporal_graphs(model)
        self._originals = []
        for m in self.modules:
            self._originals.append(m.logits)
            m.logits = self._wrap(m.logits, m)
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
        for m in self.modules:
            m._tilt = (direction, gain)

    def clear(self):
        for m in self.modules:
            m._tilt = (None, None)


@torch.no_grad()
def per_window_mae(model, tilt, split, raw, scaler, config, direction, strength, device="cpu"):
    """MAE per (window, horizon-block) for one tilt applied to the whole split: (n,) over windows."""
    batch = int(config["batch_size"])
    adj = torch.as_tensor(config["_adjacency"], dtype=torch.float32)
    out = []
    for i in range(0, len(split["index"]), batch):
        idx = np.arange(i, min(i + batch, len(split["index"])))
        x, y, slot, kw = util.batch_for(model, split, idx, raw, scaler, config)
        tilt.set(direction, torch.full((len(idx), int(config["num_nodes"])), float(strength)))
        p = model(x, slot=slot, adjacency=adj, **kw)
        tilt.clear()
        err = (p - y).abs()
        mask = (y != 0)
        out.append((err * mask).sum(dim=(1, 2)).numpy() / np.maximum(mask.sum(dim=(1, 2)).numpy(), 1))
    return np.concatenate(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_path", default="config/PEMS08.json")
    ap.add_argument("--run", required=True, help="a finished run directory holding checkpoint_best.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--strengths", default="-2,-1.5,-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1,1.5,2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)

    ckpt = os.path.join(a.run, "checkpoint_best.pt")
    if not os.path.exists(ckpt):
        raise SystemExit(f"no checkpoint at {ckpt}: the oracle measures a trained model's blind spot, and there is no "
                         f"trained model to measure. Refusing to report a number without one.")
    config = json.load(open(a.config_path))
    run_config = json.load(open(os.path.join(a.run, "config.json")))
    config["arm"] = run_config.get("arm", "base")
    if config["arm"] != "base":
        raise SystemExit(f"the oracle is about the backbone, and {a.run} is the {config['arm']!r} arm")
    config["num_nodes"] = int(np.load(os.path.join(config["data"], f"{config['dataset_class']}.npz"))["data"].shape[1])

    raw = np.load(os.path.join(config["data"], f"{config['dataset_class']}.npz"))["data"][:, :, 0].astype(np.float64)
    scaler = util.StandardScaler(*[json.load(open(os.path.join(config["data"], "scaler.json")))[k] for k in ("mean", "std")])
    config["_adjacency"] = np.asarray(pickle.load(open(config["adjacency matrix"], "rb"))[2], dtype=np.float32)
    model = build_model(config, "base")
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval()
    split = load_split(config["data"], a.split)

    tilt = Tilt(model)
    base = per_window_mae(model, tilt, split, raw, scaler, config,
                          torch.zeros(config["input_length"], config["input_length"]), 0.0, a.device)
    grid = [float(s) for s in a.strengths.split(",")]
    best = np.full(len(split["index"]), np.inf)
    best_dir = np.empty(len(split["index"]), dtype=object)
    best_strength = np.zeros(len(split["index"]))
    per_direction = {}
    started = time.time()
    for name, d in directions(config["input_length"]).items():
        d = torch.as_tensor(d)
        row = []
        for s in grid:
            m = per_window_mae(model, tilt, split, raw, scaler, config, d, s, a.device)
            row.append(float(m.mean()))
            better = m < best
            best[better] = m[better]
            best_dir[better] = name
            best_strength[better] = s
        per_direction[name] = {"by_strength": dict(zip([str(s) for s in grid], [round(v, 4) for v in row])),
                               "best": round(min(row), 4)}
        print(f"{name:<20} best strength MAE {min(row):.4f} | at {grid[int(np.argmin(row))]:+.2f}", flush=True)

    gain = base - best
    blocks = util.day_blocks(np.asarray(split["index"]) - config["input_length"], config["output_dim"])
    interval = util.paired_bootstrap(base, best, np.ones(len(base), bool), blocks)
    report = {
        "run": a.run, "split": a.split, "windows": int(len(base)), "dataset": config["dataset_class"],
        "base_mae": round(float(base.mean()), 4), "oracle_mae": round(float(best.mean()), 4),
        "oracle_gain": round(float(gain.mean()), 4),
        # the bootstrap returns best minus base; the gain is base minus best, so the interval flips
        "oracle_gain_interval": [round(-interval["hi"], 4), round(-interval["lo"], 4)],
        "windows_improved_share": round(float((gain > 1e-9).mean()), 4),
        "chosen_direction_counts": {str(k): int((best_dir == k).sum()) for k in sorted(set(best_dir.tolist()))},
        "chosen_strength_mean": round(float(best_strength.mean()), 4),
        "per_direction": per_direction, "grid": grid,
        "verdict": ("DEAD: no tilt of this shape reaches 0.10 MAE with the target in hand"
                    if gain.mean() < 0.10 else
                    "ALIVE: the family has room; build it and run the falsifier"
                    if gain.mean() >= 0.15 else
                    "BORDERLINE: between 0.10 and 0.15; a decision, not a measurement"),
        "seconds": round(time.time() - started, 1),
    }
    out = a.out or os.path.join(a.run, f"oracle_tilt_{a.split}.json")
    open(out, "w").write(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("base_mae", "oracle_mae", "oracle_gain", "oracle_gain_interval",
                                             "windows_improved_share", "verdict", "seconds")}, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
