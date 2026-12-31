# regformer

A traffic forecaster that learns, cell by cell, when the value one week earlier beats its own prediction.

**No result exists yet.** Nothing in this repository has been trained on a real dataset. The one sentence that says
so is in "The falsifier" below, and it gets deleted the day it stops being true.

## The problem

On the PeMS traffic benchmarks, a large share of test cells repeat their value one week earlier. Exploiting that is
easy: a two-line rule — if the twelve input steps equal the same twelve steps 2016 back, forecast the value 2016
back — takes about half a MAE point off a strong model. That rule is post-processing. It runs on a saved prediction
file, the network never sees the evidence, and it cannot be described as part of the model.

The rule has two properties that are also its ceiling:

* **It is exact, so it is brittle.** Twelve steps must match to the bit. A window that repeats eleven of twelve, or
  repeats closely but not exactly, is invisible to it.
* **It cannot judge its own forecast.** Whether substituting is right depends on how good the network's own
  prediction is at that cell, which the rule never sees.

The rule, its measurements and the paper that evaluates it live in a separate repository. This one contains the
attempt to make the same structure part of the model, and nothing else.

## The model

The backbone is the published DSTFGCN architecture, vendored unchanged (see "The vendored backbone"). Over it:

```
w   = tanh(z) * 1[v != 0] * ramp(epoch)          the gate's weight, per (window, horizon, sensor)
out = y + w * (v - y)                            y is the backbone's forecast, v the value one lag earlier
```

`z` is a small head — 392 parameters, 0.04% of the backbone — reading two things:

* **ten repeat-evidence features** from the input window and the week-earlier window: exact match, match fraction,
  number of matching steps, mean and maximum deviation in the sensor's own spread, the lagged window's dispersion,
  how often this sensor repeated over the last day, how often it repeats over the training split, whether it is
  frozen, and its level;
* **the model's own disagreement** with the lagged value, `(y - v) / node_scale`, per horizon.

The second input is what the rule cannot have: the gate is not asking "does the window repeat" but "does the
week-earlier value beat what I am about to predict". The first is what lets it act where the rule cannot: eleven of
twelve is visible to it.

Three details carry the design, and each is a test:

* **The readouts initialise at exactly zero**, so at epoch 0 the arm returns the backbone's forecast bit for bit
  (`tests/test_identity.py`). Every later difference is the mechanism's, not a structural change.
* **The gate carries its own decision objective** — a binary cross-entropy on "will the week-earlier value be closer
  than my own forecast at this cell", relabelled every step from the current backbone — on top of the loss on the
  blended output. Without it the gate saturates at 1 everywhere and starves the backbone; that failure is measured
  and kept as a test (`tests/test_learning.py`, and section 5 of `docs/DESIGN.md`).
* **The gate is held shut for the first seven epochs and ramps open over the next six**, so the backbone is not
  competing with a gate that is open for the wrong reason at epoch 2.

## The falsifier

Written before the code. `regformer.report` computes every line of it from a run's saved checkpoint.

* **F1, the question.** On the scored test cells where the exact-match rule does **not** fire, the arm's MAE is lower
  than the backbone's, and the paired day-block 95% interval on the difference excludes zero.
* **F2, the guard.** On the cells where the rule **does** fire, the arm is not worse than the rule: the interval's
  upper bound is within +0.05 MAE.
* **F3, the mechanism.** The arm beats its capacity-matched blind control on the F1 cells, interval excluding zero.
* **F4, the duplicate guard.** F1 holds on the distinct sensors, not only on the duplicated columns the released
  arrays contain.

**Current verdict: not yet run.** No arm in this repository has been trained on real data, so no verdict exists, and
no MAE appears anywhere in this repository. When a run exists, its verdict replaces this paragraph.

## How to run it

```bash
pip install -r requirements.txt
export PYTHONPATH=src
python3 -m pytest tests -q                     # 10 tests, ~10 s on a CPU, no data, no GPU

# a real run: prepare, both arms on the same budget, the blind control, then the falsifier
DATASET=PEMS08 RAW=/path/PEMS08.npz ADJ=/path/adj_O8.pkl EPOCHS=60 SEED=0 ./scripts/run_pair.sh
```

`notebooks/01_first_run.ipynb` is the same chain on Colab. Every run directory holds its config, metadata, history,
checkpoints, predictions and metrics, and checkpoints every epoch, so a lost session resumes the same run:

```bash
python3 -m regformer.train --prepared runs/prepared-pems08 --arm gate --run-dir runs --epochs 60 --resume runs/<run id>
```

## What the numbers will and will not mean

* The number that counts is **F1's interval**, not an MAE. The arm competes with a rule, not with a leaderboard.
* A run at sixty epochs is a **signal**: both arms are undertrained, so neither MAE may be quoted, including as a
  comparison. A **result** is the released protocol at three seeds, and `regformer.report` labels its own output
  `SIGNAL` until then.
* A gain that disappears under F3 is parameters, not repetition. A gain that disappears under F4 lives on duplicated
  sensors, which is an artefact of the released arrays and not a forecasting result.
* The published number the measurement repository reports is on the released architecture at its own protocol. This
  repository does not reproduce it and does not claim to.

## The vendored backbone

`src/regformer/vendor/dstfgcn/` is our implementation of the published architecture, copied byte for byte from the
measurement repository, with `PROVENANCE.json` recording the source and the sha256 of every file.

**Why a copy rather than a pinned dependency.** The measurement repository is private and is not on any package
index, so a `git+https://` pin cannot be resolved by anyone who clones this repository, and a dependency that cannot
be installed is not a dependency. A copy plus a pin is auditable by anyone: `tests/test_vendor.py` fails if a
vendored file drifts from its recorded hash, and, when the upstream tree is on disk (`REGFORMER_UPSTREAM=/path/to/it`),
compares the two byte for byte so divergence is caught in either direction. The pin is the hash, not a git ref: the
archive the copy came from carries no git history, and a commit id would be a claim this repository cannot verify.

If the backbone is ever changed on purpose, the change belongs upstream first, then here, with the manifest updated
in the same commit — and the paper's description of the backbone has to change with it.

## Layout

```
src/regformer/gate.py          the evidence, the head, the arm
src/regformer/train.py         the arm registry and the training CLI
src/regformer/training.py      the loop: batches, loss, evaluation, checkpoint rule, resume
src/regformer/data.py          chronological splits and the week-lagged batch
src/regformer/report.py        the falsifier
src/regformer/metrics.py       MAE, MAPE, the gate's precision and recall, the paired day-block bootstrap
src/regformer/vendor/          the pinned backbone
tests/                        identity, evidence, causality, learning (the saturation guard), report, vendor pin
docs/DESIGN.md                the alternatives, the falsifier, the failure that shaped it, the run plan
```

## Licence

MIT, as the upstream repository. The architecture is cited (Pan et al., *Neural Networks* 201, 2026, 108989); the
code here is ours.
