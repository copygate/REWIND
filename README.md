# REWIND

REWIND: REusing Weekly INput Data for Traffic Flow Forecasting

This repository contains the implementation of REWIND, a traffic flow forecaster that learns, cell by cell, when the
observation one week earlier (2016 five-minute steps, strictly before the forecast origin) beats its own forecast. The
backbone is a reimplementation of the published DSTFGCN architecture, described in `docs/PROVENANCE.md`; the model adds
a small learned gate at its output and trains it jointly with the backbone. **No result exists yet:** nothing here has
been trained on a real dataset, and no MAE from a real dataset appears anywhere in this repository. The only numbers in
it are the synthetic fixture's, in section 5 of `docs/DESIGN.md`, and they say nothing about PeMS. "What the numbers
will and will not mean" below says what would count as one.

## Environment

* Python 3.10
* PyTorch 2.0 or newer (tested on 2.14.1, CPU)
* NumPy 1.24 or newer (tested on 2.2.6)
* pytest 7.0 or newer, for the tests

```bash
pip install -r requirements.txt
```

## Dataset

No dataset is shipped here. The released arrays are not ours to redistribute, so this repository says where to get
them and what they must look like instead.

Step 1: download the released PeMS arrays. The copy this code reads is the one the DSTFGCN authors publish on
[Baidu Yun](https://pan.baidu.com/s/17Gx55aVhqMpAePet4g0tkg?pwd=gfwy) (access code `gfwy`); the same arrays ship with
ASTGCN and with most of the PeMS literature.

Step 2: put each dataset's array, and the adjacency the config names, in these two places:

```
data/PEMS08/PEMS08.npz    key `data`, float, shape (steps, nodes, channels), channel 0 the five-minute flow
                          PEMS08: (17856, 170, 3). A zero is a missing measurement, not a flow of zero.
data/graph/adj_O8.pkl     a pickle of a three-item list whose third item is the (nodes, nodes) adjacency
                          PEMS08: (170, 170), float32, symmetric, binary, 548 non-zero entries
```

The two other configs follow the same pattern: `data/PEMS03/PEMS03.npz` (358 nodes, one channel) with
`data/graph/adj_O3.pkl` (1092 non-zero entries), and `data/PEMS04/PEMS04.npz` (307 nodes) with `data/graph/adj_O4.pkl`
(680). The adjacency is the connectivity graph built from the released `<dataset>.csv` distance file, whose rows are
`from,to,cost`: an edge becomes 1 in both directions, and the diagonal stays 0. `pre_process_data.py` reads the
pickle, not the CSV, and prints the shape of the array it found, so a wrong file fails loudly rather than quietly.

Step 3: run `pre_process_data.py` to obtain the three split files the model reads:

```bash
python pre_process_data.py --dataset PEMS08 --config config/PEMS08.json
```

It writes `data/PEMS08/{train,val,test}.npz` with `x`, `y` and `index`, where `index` is the first target step of each
window. The splits are chronological and share no target step. `index` is our one addition to the published split
format: a window that cannot be placed on the series cannot be given a time slot or a week-earlier value. The script
also writes `scaler.json`, the training mean and standard deviation the model standardises its input with.

## Train command

```bash
python train.py --config_path='config/PEMS08.json' --device='cuda:0' --arm rewind
```

`--arm` chooses what is trained: `base` (the backbone alone), `rewind` (the model), `rewind_blind` (the
capacity-matched control: the same head, the evidence replaced by zeros) and `rewind_sim` (the ablation without the
model's own disagreement term). Training another dataset only requires pointing `--config_path` at its config. A
wiring check that costs seconds instead of hours is `--smoke`: one epoch on sixteen windows, with the gate's warmup
disabled.

Each run writes a directory under the config's `save`, holding its config, metadata, history, both checkpoints, both
prediction sets, its metrics and its status, and it checkpoints every epoch, so a lost session resumes the same run:

```bash
python train.py --config_path='config/PEMS08.json' --arm rewind --resume save/<run id> --epochs <total>
```

`--epochs` is the total the run is aiming at, not the number of epochs to add.

## Tests

```bash
python3 -m pytest tests -q
```

The suite runs on a CPU in about half a minute, with no data and no GPU. It covers identity at epoch 0 (the arm is the
backbone bit for bit while the gate is shut), the evidence, causality (nothing at or after the origin is read), the
saturation guard and its ablation, the falsifier's arithmetic and its agreement with a run's own metrics, the batch
builders, the backbone pin, and the oracle screen.

## The falsifier

`report.py` scores a finished run against the rule, from the predictions the run saved:

```bash
python report.py --config_path config/PEMS08.json --arm-run save/rewind-s1-... --base-run save/base-s1-... \
                 --blind-run save/rewind_blind-s1-...
```

* **F1, the question.** On the scored test cells where the exact-match rule does **not** fire, REWIND's MAE is lower
  than the backbone's, and the paired day-block 95% interval on the difference excludes zero.
* **F2, the guard.** On the cells where the rule **does** fire, REWIND is not worse than the rule: the interval's
  upper bound is within +0.05 MAE.
* **F3, the mechanism.** REWIND beats its capacity-matched blind control on the F1 cells, interval excluding zero.
* **F4, the duplicate guard.** F1 holds on the distinct sensors, not only on the duplicated columns.

The verdict is `ALIVE`, `DEAD`, `FAILS THE GUARD`, `RULE-EQUIVALENT` or `DUPLICATE ARTEFACT`, by the rules fixed in
`docs/DESIGN.md` before the model was built.

**Current verdict: not yet run.** No arm in this repository has been trained on real data, so no verdict exists, and
no MAE on real data appears anywhere in this repository. When a run exists, its verdict replaces this paragraph.

## What the numbers will and will not mean

* The number that counts is **F1's interval**, not an MAE. The model competes with a rule, not with a leaderboard.
* A run at sixty epochs is a **signal**: both arms are undertrained, so neither MAE may be quoted, including as a
  comparison. A **result** is the released protocol at three seeds, and `report.py` labels its own output `SIGNAL`
  until then.
* A gain that disappears under F3 is parameters, not repetition. A gain that disappears under F4 lives on duplicated
  sensors, which is an artefact of the released arrays and not a forecasting result.
* The published 13.45 is the authors' number on their architecture at their protocol. This repository does not
  reproduce it and does not claim to.

## The model

```
w   = tanh(z) * 1[v != 0] * ramp(epoch)          the gate's weight, per (window, horizon, sensor)
out = y + w * (v - y)                            y the backbone's forecast, v the value one lag earlier
```

`z` is a small head, 392 parameters, 0.08% of the backbone at PeMS08 shapes, reading ten repeat-evidence features from
the input window and the week-earlier window (exact match, match fraction, number of matching steps, mean and maximum
deviation in the sensor's own spread, the lagged window's dispersion, the recent match rate over the last day, the
per-sensor copy propensity, the frozen share, the level) and the model's own disagreement with the lagged value,
`(y - v) / node_scale`, per horizon.

Three details carry the design, and each is a test: the readouts initialise at exactly zero, so at epoch 0 the model is
the backbone bit for bit (`tests/test_identity.py`); the gate carries its own decision objective, a binary cross-entropy
on "will the week-earlier value be closer than my own forecast here", relabelled every step from the current backbone,
because without it the gate saturates and starves the backbone (`tests/test_learning.py`, and section 5 of
`docs/DESIGN.md`); and the gate is held shut for the first seven epochs and ramps open over the next six.

## Layout

```
train.py               the entry point: one arm, one config, one run directory
engine.py              the trainer: the model registry, the optimiser, the train and eval steps
util.py                the splits, the batches, the scaler, the metrics, the paired day-block bootstrap
pre_process_data.py    the released array and graph -> the three split files
report.py              the falsifier: a finished run's saved predictions -> the verdict
oracle_tilt.py         a pre-run upper bound on input-modulated temporal graphs, measured before anything is trained
artifacts.py           the run directory: config, metadata, history, checkpoints, predictions, status
model/                 the backbone (DSTFGCN.py, spatial_block.py, temporal_block.py, linear_block.py), and REWIND.py
config/                one config per dataset
tests/                 identity, evidence, causality, learning (the saturation guard), report, provenance
docs/DESIGN.md         the alternatives, the falsifier, the failure that shaped it, the run plan
docs/PROVENANCE.md     what the backbone is, what it was taken from, and what was deliberately not taken
notebooks/             one Colab notebook that runs the commands above
```

## Cite

Cite Pan et al. for the architecture the backbone reimplements, and cite the entry below for this code. The paper
behind this model is not published yet, so the software entry is what to cite in the meantime.

If you use the backbone's architecture, cite the paper it reimplements:

```
@article{DSTFGCN,
author = {Tianyi Pan and Xinyuan Zhou and Shiyong Lan and Wenwu Wang and Hongyu Yang and Zheng Li and Zhiang Hou and Yao Ren},
title = {DSTFGCN: A dynamic spatial-temporal fusion graph convolution network for traffic flow forecasting},
journal = {Neural Networks},
volume = {201},
pages = {108989},
year = {2026},
doi = {https://doi.org/10.1016/j.neunet.2026.108989}}
```

If you use this code, cite it:

```
@misc{rewind2026,
author = {Mugahed, Abdulkhalek},
title = {REWIND: REusing Weekly INput Data for Traffic Flow Forecasting},
year = {2026},
howpublished = {\url{https://github.com/copygate/REWIND}},
note = {The paper behind this model is not yet published; cite this entry in the meantime}
}
```

The architecture is cited; the code is not copied. There is no vendored copy of the authors' release in this
repository, and none of it is imported or called: `model/` is our implementation, written from the paper's method
section, and `docs/PROVENANCE.md` records what that means. Our code is MIT (`LICENSE`); the data is not ours and is
not redistributed here.
