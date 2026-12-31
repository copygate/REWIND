# REWIND

**REWIND: REusing Weekly INput Data for Traffic Flow Forecasting**

REWIND is a traffic flow forecaster that learns, cell by cell, when the observation one week earlier — 2016 five-minute
steps, strictly before the forecast origin — beats its own prediction. It is our reimplementation of the published DSTFGCN backbone (see `docs/PROVENANCE.md`) with a small learned
gate at its output, trained jointly, and it
exists to answer one question: can the week-lag repetition that post-processing rules exploit be the model's own
decision instead? **No result exists yet.** The paragraph under "What the numbers mean" says what would count as one.

## Environment

* Python 3.10
* Torch 2.0 or newer (CPU is enough to run the tests)
* NumPy 1.24 or newer

```bash
pip install -r requirements.txt
```

## Dataset

Step 1: download the released arrays (for example from the DSTFGCN repository's Baidu link, access code `gfwy`), and
put each dataset's `.npz` under `data/<dataset>/`, with the released graph pickles under `data/graph/`:

```
data/PEMS08/PEMS08.npz          the released array, key `data`, shape (steps, nodes, channels)
data/graph/adj_O8.pkl           the released adjacency pickle
```

Step 2: run `pre_process_data.py` to obtain the three split files the model reads:

```bash
python pre_process_data.py --dataset PEMS08 --config config/PEMS08.json
```

It writes `data/PEMS08/{train,val,test}.npz` with `x`, `y` and `index`, where `index` is the first target step of each
window. The splits are chronological and share no target step. `index` is our one addition to the published split
format: a window that cannot be placed on the series cannot be given a time slot or a week-earlier value.

## Train command

```bash
python train.py --config_path='config/PEMS08.json' --device='cuda:0' --arm rewind
```

`--arm` chooses what is trained: `base` (the backbone alone), `rewind` (the model), `rewind_blind` (the
capacity-matched control: the same head, the evidence replaced by zeros) and `rewind_sim` (the ablation without the
model's own disagreement term). Each run writes a directory under the config's `save` holding its config, metadata,
history, both checkpoints, both prediction sets, its metrics and its status, and it checkpoints every epoch, so a lost
session resumes the same run:

```bash
python train.py --config_path='config/PEMS08.json' --arm rewind --resume save/<run id>
```

## The falsifier

`report.py` scores a finished run against the rule, from its saved predictions:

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

The verdict is `ALIVE`, `DEAD`, `FAILS THE GUARD` or `RULE-EQUIVALENT`, by the rules fixed in `docs/DESIGN.md` before
the model was built.

**Current verdict: not yet run.** No arm in this repository has been trained on real data, so no verdict exists, and
no MAE appears anywhere in this repository. When a run exists, its verdict replaces this paragraph.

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

`z` is a small head — 392 parameters, 0.04% of the backbone — reading ten repeat-evidence features from the input window
and the week-earlier window (exact match, match fraction, number of matching steps, mean and maximum deviation in the
sensor's own spread, the lagged window's dispersion, the recent match rate over the last day, the per-sensor copy
propensity, the frozen share, the level) and the model's own disagreement with the lagged value, `(y - v) / node_scale`,
per horizon.

Three details carry the design, and each is a test: the readouts initialise at exactly zero, so at epoch 0 the model is
the backbone bit for bit (`tests/test_identity.py`); the gate carries its own decision objective, a binary cross-entropy
on "will the week-earlier value be closer than my own forecast here", relabelled every step from the current backbone,
because without it the gate saturates and starves the backbone (`tests/test_learning.py`, and section 5 of
`docs/DESIGN.md`); and the gate is held shut for the first seven epochs and ramps open over the next six.

## Layout

```
train.py               the entry point: one arm, one config, one run directory
engine.py              the trainer: model registry, optimiser, the train and eval steps
util.py                data, batches, the scaler, the metrics, the paired day-block bootstrap
pre_process_data.py    the released array and graph -> the three split files
report.py              the falsifier
model/DSTFGCN.py       the backbone; spatial_block.py, temporal_block.py, linear_block.py
model/REWIND.py     the model: the evidence, the head, the gate
config/                one config per dataset
tests/                 identity, evidence, causality, learning (the saturation guard), report, provenance
docs/DESIGN.md         the alternatives, the falsifier, the failure that shaped it, the run plan
docs/PROVENANCE.md     what the backbone is, what it was taken from, and what was deliberately not taken
```

## Cite

If you use the backbone, cite the architecture it implements:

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

The implementation in `model/` is ours, written from the paper's method section; the architecture is cited, the code is
not copied.
