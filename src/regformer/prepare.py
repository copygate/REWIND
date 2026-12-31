"""Prepare a dataset for the arms: raw array, adjacency, split boundaries, z-score scalars, and their checksums.

    python3 -m regformer.prepare --dataset PEMS04 --raw PEMS04.npz --adjacency adj_O4.pkl --out runs/prepared-pems04

Writes prepared.npz with the raw array, the adjacency, the chronological split step indices, and the scalars, plus a
prepared.json carrying the sha256 of every input and of the output, so a run's metadata can name what it consumed.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from regformer.data import chronological_splits
from regformer.artifacts import sha256_file

# the released graph files, by their own names; the reader fetches them, nothing is redistributed here
GRAPH = {"PEMS04": "data/graph/adj_O4.pkl", "PEMS08": "data/graph/adj_O8.pkl", "PEMS03": "data/graph/adj_O3.pkl"}
GRAPH_ROOT = "data/graph"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--adjacency", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-x", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=12)
    a = ap.parse_args()

    raw_path = a.raw or f"data/{a.dataset}/{a.dataset}.npz"
    raw = np.load(raw_path)["data"][:, :, 0].astype(np.float64)   # float64, as the kernels compute the scalars
    T, N = raw.shape
    adj_path = a.adjacency or f"{GRAPH_ROOT}/{GRAPH[a.dataset]}"
    with open(adj_path, "rb") as f:
        adj = np.asarray(pickle.load(f)[2], dtype=np.float32)

    sp = chronological_splits(T, seq_x=a.seq_x, horizon=a.horizon)
    # one scalar mean and std over the stacked TRAIN windows, applied to inputs only; targets stay raw
    # the kernels' definition, kept exactly: int(0.6 T) - seq_x - horizon + 1 windows, stacked from step 0. Any other
    # count moves the scalars in the fifth decimal and every arm's numbers with them.
    n_win = int(0.6 * T) - a.seq_x - a.horizon + 1
    tot = totsq = 0.0
    cnt = 0
    for i in range(0, n_win, 500):
        blk = np.stack([raw[j:j + a.seq_x] for j in range(i, min(i + 500, n_win))])
        tot += float(blk.sum()); totsq += float((blk ** 2).sum()); cnt += blk.size
    mean = tot / cnt
    std = float(np.sqrt(totsq / cnt - mean ** 2))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "prepared.npz", raw=raw, adjacency=adj,
                        train=sp["train"]["step"], val=sp["val"]["step"], test=sp["test"]["step"],
                        mean=mean, std=std, seq_x=a.seq_x, horizon=a.horizon)
    info = {"dataset": a.dataset, "nodes": int(N), "steps": int(T),
            "splits": {k: {"count": int(len(v["step"])), "first": int(np.min(v["step"])),
                           "last": int(np.max(v["step"]))} for k, v in sp.items()},
            "mean": mean, "std": std,
            "sha256": {"raw": sha256_file(raw_path), "adjacency": sha256_file(adj_path),
                       "prepared": sha256_file(out / "prepared.npz")}}
    (out / "prepared.json").write_text(json.dumps(info, indent=1))
    print(f"{a.dataset}: {T} steps, {N} nodes | scalars mean {mean:.6f} std {std:.6f} | "
          f"train {info['splits']['train']['count']:,} val {info['splits']['val']['count']:,} "
          f"test {info['splits']['test']['count']:,} | wrote {out}/prepared.npz")


if __name__ == "__main__":
    main()
