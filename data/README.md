# data

No dataset is shipped here. Put the released files where `pre_process_data.py` and `config/<dataset>.json` expect them:

```
data/PEMS08/PEMS08.npz        the released array, key `data`, shape (steps, nodes, channels)
data/graph/adj_O8.pkl         the released adjacency pickle
```

Then run `python pre_process_data.py --dataset PEMS08 --config config/PEMS08.json`, which writes
`data/PEMS08/{train,val,test}.npz`. Those three files are derived, and are ignored by git.
