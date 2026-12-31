# data

No dataset is shipped here: the released arrays are not ours to redistribute. Put them where
`pre_process_data.py` and `config/<dataset>.json` expect them:

```
data/PEMS08/PEMS08.npz    key `data`, float, shape (steps, nodes, channels), channel 0 the five-minute flow
                          PEMS08: (17856, 170, 3); a zero is a missing measurement
data/graph/adj_O8.pkl     a pickle of a three-item list whose third item is the (nodes, nodes) adjacency
                          PEMS08: (170, 170), float32, symmetric, binary, 548 non-zero entries
```

The same two files exist per dataset: `PEMS03.npz` (358 nodes, one channel) with `adj_O3.pkl` (1092 non-zero
entries), and `PEMS04.npz` (307 nodes) with `adj_O4.pkl` (680). The adjacency is the connectivity graph built from the
released `<dataset>.csv`, whose rows are `from,to,cost`: an edge becomes 1 in both directions and the diagonal stays 0.

Then run `python pre_process_data.py --dataset PEMS08 --config config/PEMS08.json`, which writes
`data/PEMS08/{train,val,test}.npz` and `scaler.json`. Those four files are derived, and are ignored by git.
