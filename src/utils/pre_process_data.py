"""Build the three split files the model reads, from the released array and the released graph.

    python3 src/utils/pre_process_data.py --dataset PEMS08

Reads  data/PEMS08/PEMS08.npz          the released array, key `data`, shape (steps, nodes, channels)
       data/graph/adj_O8.pkl           the released adjacency pickle (entry 2)
Writes data/PEMS08/{train,val,test}.npz with

       x      (n, input_length, nodes, 1)   the input window, oldest step first
       y      (n, output_dim,  nodes, 1)    the target window
       index  (n,)                          the first target step of each window

`index` is our one addition to the published repository's split files, and it is there because a window that cannot be
placed on the series cannot be given a time slot or a week-earlier value. The splits are chronological and share no
target step; the input_length + output_dim steps between two splits are dropped so that no window straddles a boundary.
"""
import argparse
import json
import os
import pickle

import numpy as np

SPLITS = (("train", 0.0, 0.6), ("val", 0.6, 0.8), ("test", 0.8, 1.0))


def build_windows(raw, lo, hi, input_length, output_dim):
    """Windows whose first target step lies in [lo, hi), as the released repository builds them."""
    first_target_step = max(lo + input_length, input_length)
    last_target_step = hi - output_dim
    target_steps = np.arange(first_target_step, last_target_step + 1, dtype=np.int64)
    windows_inputs = np.stack([raw[t - input_length:t] for t in target_steps])[:, :, :, None]
    windows_targets = np.stack([raw[t:t + output_dim] for t in target_steps])[:, :, :, None]
    return windows_inputs.astype(np.float32), windows_targets.astype(np.float32), target_steps


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="PEMS08")
    parser.add_argument("--data", default=None, help="folder holding <dataset>.npz (default: data/<dataset>)")
    parser.add_argument("--adjacency", default=None, help="the released adjacency pickle")
    parser.add_argument("--input-length", type=int, default=12)
    parser.add_argument("--output-dim", type=int, default=12)
    parser.add_argument("--config", default=None, help="a config file to read the lengths from")
    args = parser.parse_args(argv)

    if args.config:
        config = json.load(open(args.config))
        args.input_length, args.output_dim = config["input_length"], config["output_dim"]
        args.data = args.data or config["data"]
        args.adjacency = args.adjacency or config["adjacency matrix"]

    folder = args.data or os.path.join("data", args.dataset)
    array_path = os.path.join(folder, f"{args.dataset}.npz")
    adjacency_path = args.adjacency or os.path.join("data", "graph", f"adj_O{args.dataset[-2:].lstrip('0')}.pkl")
    raw_array = np.load(array_path)["data"][:, :, 0].astype(np.float64)
    with open(adjacency_path, "rb") as file_handle:
        adjacency = np.asarray(pickle.load(file_handle)[2], dtype=np.float32)
    step_count = len(raw_array)

    for split_name, low_fraction, high_fraction in SPLITS:
        inputs, targets, target_steps = build_windows(raw_array, int(step_count * low_fraction), int(step_count * high_fraction), args.input_length, args.output_dim)
        np.savez_compressed(os.path.join(folder, f"{split_name}.npz"), x=inputs, y=targets, index=target_steps)
        print(f"{split_name}: {len(target_steps):,} windows, x {inputs.shape}, y {targets.shape}, "
              f"first target step {int(target_steps[0]) if len(target_steps) else None}")

    scaler = {"mean": float(np.load(os.path.join(folder, "train.npz"))["x"].mean()),
              "std": float(np.load(os.path.join(folder, "train.npz"))["x"].std())}
    print(f"train scaler: mean {scaler['mean']:.6f} std {scaler['std']:.6f} | nodes {raw_array.shape[1]} | steps {step_count}")
    json.dump(scaler, open(os.path.join(folder, "scaler.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
