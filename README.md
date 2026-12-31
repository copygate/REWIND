# REWIND

REWIND: REusing Weekly INput Data for Traffic Flow Forecasting

![The REWIND framework: the backbone, the repeat gate and the blend](docs/figure-2-rewind-architecture.png)

This repository contains the implementation of REWIND, a traffic flow forecaster that learns, cell by cell, when the
observation one week earlier (2016 five-minute steps, strictly before the forecast origin) beats its own forecast. The
backbone is a reimplementation of the published DSTFGCN architecture, described in `docs/PROVENANCE.md`; the model adds
a small learned gate at its output and trains it jointly with the backbone. **No result exists yet:** nothing here has
been trained on a real dataset, and no MAE from a real dataset appears anywhere in this repository. The only numbers in
it are the synthetic fixture's, in section 5 of `docs/DESIGN.md`, and they say nothing about PeMS. "What the numbers
will and will not mean" below says what would count as one.

## Environment

Measured in the environment this repository was last verified in, and pinned in `requirements.txt`:

* Python 3.10.12
* PyTorch 2.14.1 (CPU build)
* NumPy 2.2.6
* pytest 9.2.0

```bash
pip install -r requirements.txt
```

No CUDA version is pinned, because none was measured here. `torch==2.14.1` resolves to the CUDA build
(`2.14.1+cu130`) on Linux; on a machine without a GPU install the CPU wheel explicitly,
`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu`, which is what the numbers below were
measured on. The test suite needs no GPU: it runs on one CPU core in about a minute. The GPU runs were done on hosted T4 runtimes, whose exact CUDA build is recorded in those runs'
own logs rather than in this file.

## Datasets

All four PeMS benchmarks ship in `data/` with their adjacency graphs: 110 MiB in total, the largest file 43.7 MB.
Nothing has to be downloaded, and no account anywhere is needed to check the bytes.

| dataset | nodes | edges | array shape | channels | train / val / test windows |
|---|---|---|---|---|---|
| PEMS03 | 358 | 546 | (26,208, 358, 1) | 1 | 15,701 / 5,219 / 5,219 |
| PEMS04 | 307 | 340 | (16,992, 307, 3) | 3 | 10,172 / 3,375 / 3,376 |
| PEMS07 | 883 | 866 | (28,224, 883, 1) | 1 | 16,911 / 5,622 / 5,622 |
| PEMS08 | 170 | 274 | (17,856, 170, 3) | 3 | 10,690 / 3,548 / 3,549 |

Edges are undirected pairs with a nonzero entry in the adjacency that ships with the release; the matrix is symmetric
and its diagonal is zero. The array shape is `(steps, nodes, channels)` as stored, and only the first channel is the
flow the model reads. The window counts are what `src/utils/pre_process_data.py` produces for each dataset: 60/20/20 by
step, with the `input_length + output_dim` steps at each boundary dropped so that no window straddles it.

```bash
python data/download.py            # every file against data/SHA256SUMS; exit 0 means intact
```

`data/README.md` gives each file's source, shape, digest and licence. In short: the arrays are Caltrans PeMS
measurements, not ours, redistributed here for reproducibility only; the graph pickles are the ones released with the
published repository this code reimplements.

A zero is a missing measurement, not a flow of zero: zeros are fed as they are and excluded from the loss and from
every metric.

## How to run

From a fresh clone, at the repository root:

```bash
git clone https://github.com/copygate/REWIND && cd REWIND
pip install -r requirements.txt
python data/download.py                                                             # the eight files in data/
python src/utils/pre_process_data.py --dataset PEMS08 --config config/PEMS08.json    # the three split files
python src/main.py --config_path config/PEMS08.json --device cuda:0 --arm rewind     # train, then score
```

The last line is the run. `--arm` chooses what is trained: `base` (the backbone alone), `rewind` (the model),
`rewind_blind` (the capacity-matched control: the same head, the evidence replaced by zeros) and `rewind_sim` (the
ablation without the model's own disagreement term). Another dataset is another config: `--config_path
config/PEMS04.json`, with its splits built the same way. A wiring check that costs seconds instead of hours is
`--smoke`: one epoch on sixteen windows, with the gate's warmup disabled:

```bash
python src/main.py --config_path config/PEMS08.json --device cpu --arm rewind --smoke
```

A smoke run is a wiring check and says so: it writes `"smoke": true` into its config and metadata, its directory is
named `<arm>-s<seed>-smoke-<timestamp>`, and it prints what it actually measured — with the gate's warmup disabled the
arm is the repeat-last-week rule, so the run prints that rule's own score beside the arm's. `src/utils/report.py`
refuses a smoke run rather than scoring it.

**A full run is not a CPU run.** On one CPU core an epoch of PeMS08 at the shipped `batch_size: 32` needs more memory
than a 2 GB machine has (it was killed at 2 GB before the first batch of 8), and roughly ten minutes when it does fit;
`--device cpu` is the smoke path, and `--device cuda:0` is the training path. Preprocessing needs about 4 GB for
PEMS07 (`~1.6 GB` for PEMS03, under 1 GB for PEMS04 and PEMS08), and a machine that runs out of memory is killed with
no message, so check `free -g` before building the 883-node splits.

Each run writes a directory under the config's `save`, holding its config, metadata, history, both checkpoints, both
prediction sets, its metrics and its status, and it checkpoints every epoch, so a lost session resumes the same run:

```bash
python src/main.py --config_path config/PEMS08.json --arm rewind --resume save/<run id> --epochs <total>
```

`--epochs` is the total the run is aiming at, not the number of epochs to add.

## Code structure

```
.
├── src
│   ├── main.py                  the entry point: one arm, one config, one run directory
│   ├── module
│   │   ├── __init__.py
│   │   ├── DSTFGCN.py           the backbone: the published architecture, our implementation
│   │   ├── REWIND.py            the model: the repeat gate over the backbone
│   │   ├── linear_block.py      Section 4.4, the linear transformation block
│   │   ├── spatial_block.py     Sections 4.3-4.4: diffusion over the topology, the dynamic graph
│   │   └── temporal_block.py    Sections 4.2.1-4.2.2: the causal TCN, the periodic temporal graph
│   └── utils
│       ├── artifacts.py         the run directory: config, metadata, history, checkpoints, predictions, status
│       ├── engine.py            the trainer: the arm registry, the optimiser, the train and eval steps
│       ├── oracle_tilt.py       a pre-run upper bound on input-modulated temporal graphs
│       ├── pre_process_data.py  the released array and graph -> the three split files
│       ├── report.py            the falsifier: a finished run's saved predictions -> the verdict
│       └── util.py              the splits, the batches, the scaler, the metrics, the day-block bootstrap
├── config                       one config per dataset
├── data                         the four arrays, their graphs, their digests, and the checker
├── docs                         DESIGN.md, PROVENANCE.md, RENAME.md, SKILLS-AUDIT.md, the framework figure
├── notebooks                    one Colab notebook that runs the commands above
├── scripts                      provenance_check.py, the textual comparison with the authors' release
├── tests                        identity, evidence, causality, learning, report, oracle, rename, provenance
├── .gitignore
├── LICENSE
├── pytest.ini
├── README.md
└── requirements.txt
```

`src/utils/` is a namespace package and carries no `__init__.py`: the rename proof matches its baseline by basename,
and a second `__init__.py` would make that mapping ambiguous (`docs/RENAME.md`). Run everything from the repository
root; the configs' paths are relative to it.

## Tests

```bash
python -m pytest tests -q
```

Nineteen tests, about a minute on one CPU core, with no data and no GPU. Two of them are the chain rather than the
parts: `tests/test_end_to_end.py` runs the four entry points as a user runs them, from a directory outside the
repository, and checks every artefact and the verdict at the end. The suite covers identity at epoch 0
(the arm is the backbone bit for bit while the gate is shut), the evidence, causality (nothing at or after the origin is
read), the saturation guard and its ablation, the falsifier's arithmetic and its agreement with a run's own metrics,
the batch builders, the backbone pin, and the oracle screen. Two of them are structural: that the rename changed
nothing but names (`tests/test_rename_preserves_structure.py`), and that no line of the authors' code is here
(`tests/test_no_borrowed_code.py`, and `scripts/provenance_check.py` for the textual half).

## The falsifier

`src/utils/report.py` scores a finished run against the rule, from the predictions the run saved:

```bash
python src/utils/report.py --config_path config/PEMS08.json --arm-run save/rewind-s1-... --base-run save/base-s1-... \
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
  comparison. A **result** is the released protocol at three seeds, and `src/utils/report.py` labels its own output
  `SIGNAL` until then.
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

## Provenance

The architecture is cited; the code is not copied. There is no vendored copy of the authors' release in this
repository, and none of it is imported or called: `src/module/` is our implementation, written from the paper's method
section, and `docs/PROVENANCE.md` records what that means.

That claim is measured, not asserted. `scripts/provenance_check.py` compares every `.py` file here against a fresh
clone of the authors' release, after cutting comments, collapsing whitespace inside a line and dropping lines too short
to be evidence:

```bash
python scripts/provenance_check.py --fetch
```

It exits 1, and the run of 31 December 2026 reports **21 shared lines out of the 638 normalised lines upstream** (2,282
lines here). Eleven of the 21 are on the script's open whitelist of library and framework boilerplate: `import numpy as
np`, `loss.backward()`, `if __name__ == "__main__":` and the like. The other ten are the findings it names:
`class DSTFGCN(nn.Module):`, `def forward(self, x):`, `with torch.no_grad():`, `from pathlib import Path`,
`parser = argparse.ArgumentParser()`, `outputs = []`, `def __init__(self, mean, std):`, `def get_iterator(self):`,
`def metric(pred, real):` and `engine.scheduler.step()`. Each of those ten is a class or function signature, an import,
or a framework call: no line of the authors' model, data pipeline or evaluation is shared. The whitelist lives in the
script, in the open, so a reader who disagrees with an entry can delete it and watch that line become a finding.

## Citation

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

Our code is MIT (`LICENSE`), and that licence does not reach the data: the data is Caltrans PeMS, not ours, shipped
in `data/` for reproducibility only, and `data/README.md` pins the source, the digest and the terms of every file in
it.
