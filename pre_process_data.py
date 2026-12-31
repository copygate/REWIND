"""Build the three split files the model reads, from the released array and the released graph.

    python3 pre_process_data.py --dataset PEMS08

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


def windows(raw, lo, hi, input_length, output_dim):
    """Windows whose first target step lies in [lo, hi), as the released repository builds them."""
    first = max(lo + input_length, input_length)
    last = hi - output_dim
    index = np.arange(first, last + 1, dtype=np.int64)
    x = np.stack([raw[t - input_length:t] for t in index])[:, :, :, None]
    y = np.stack([raw[t:t + output_dim] for t in index])[:, :, :, None]
    return x.astype(np.float32), y.astype(np.float32), index


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="PEMS08")
    ap.add_argument("--data", default=None, help="folder holding <dataset>.npz (default: data/<dataset>)")
    ap.add_argument("--adjacency", default=None, help="the released adjacency pickle")
    ap.add_argument("--input-length", type=int, default=12)
    ap.add_argument("--output-dim", type=int, default=12)
    ap.add_argument("--config", default=None, help="a config file to read the lengths from")
    a = ap.parse_args(argv)

    if a.config:
        cfg = json.load(open(a.config))
        a.input_length, a.output_dim = cfg["input_length"], cfg["output_dim"]
        a.data = a.data or cfg["data"]
        a.adjacency = a.adjacency or cfg["adjacency matrix"]

    folder = a.data or os.path.join("data", a.dataset)
    raw_path = os.path.join(folder, f"{a.dataset}.npz")
    adj_path = a.adjacency or os.path.join("data", "graph", f"adj_O{a.dataset[-2:].lstrip('0')}.pkl")
    raw = np.load(raw_path)["data"][:, :, 0].astype(np.float64)
    with open(adj_path, "rb") as f:
        adjacency = np.asarray(pickle.load(f)[2], dtype=np.float32)
    T = len(raw)

    for name, lo, hi in SPLITS:
        x, y, index = windows(raw, int(T * lo), int(T * hi), a.input_length, a.output_dim)
        np.savez_compressed(os.path.join(folder, f"{name}.npz"), x=x, y=y, index=index)
        print(f"{name}: {len(index):,} windows, x {x.shape}, y {y.shape}, "
              f"first target step {int(index[0]) if len(index) else None}")

    scaler = {"mean": float(np.load(os.path.join(folder, "train.npz"))["x"].mean()),
              "std": float(np.load(os.path.join(folder, "train.npz"))["x"].std())}
    print(f"train scaler: mean {scaler['mean']:.6f} std {scaler['std']:.6f} | nodes {raw.shape[1]} | steps {T}")
    json.dump(scaler, open(os.path.join(folder, "scaler.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
