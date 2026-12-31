# REWIND: the design, the alternatives, and the falsifier

**REWIND: REusing Weekly INput Data for Traffic Flow Forecasting.**

Status, 31 December 2026. **Implemented, tested, smoke-tested end to end on a CPU, not trained.** No number in this
document is a result. The falsifier in section 2 was fixed before the code, so it cannot be fitted to whatever the
first run says.

The question this model exists to answer is not "does repeating last week help". It does, on the PeMS benchmarks, and
the measurement framework in the companion repository measures by how much. The question here is whether that help can
be **the model's own decision** rather than a rule bolted onto a saved prediction file.

## 1. What is being replaced, and why it cannot be more than it is

The comparison is a two-line rule: for every window and sensor whose twelve input steps equal the same twelve steps
2016 back, forecast the value 2016 back at each horizon. Its measurements, and the paper that evaluates it, live in
the companion repository; this repository states no number about it and does not reproduce it.

Two properties make it a rule rather than a model, and both are also where the headroom is:

1. **It is exact, so it is brittle.** Twelve steps must match to the bit. A window that repeats eleven of twelve, or
   repeats closely but not exactly, is invisible to it.
2. **It cannot judge its own forecast.** Whether substituting is right depends on how good the network's own
   prediction is at that cell, which the rule never sees. A cell where the network is already right and the
   week-earlier value is a coincidence is a cell where the rule loses, and it cannot know.

## 2. The falsifier, fixed before the build

`python src/utils/report.py` computes every line of it from a run's saved predictions and prints a verdict against it.

**F1, the question.** On the scored test cells where the exact-match rule does **not** fire, REWIND's MAE is lower
than the backbone's, and the paired day-block bootstrap 95% interval on the difference excludes zero. (The rule leaves
those cells untouched, so the backbone's MAE there *is* the rule's MAE there.)

**F2, the guard.** On the cells where the rule **does** fire, REWIND is not worse than the rule: the upper bound of
the paired interval is within +0.05 MAE.

**F3, the mechanism.** REWIND beats its capacity-matched blind control (same modules, same parameters, same
compute, the repeat evidence replaced by zeros) on the F1 cells, interval excluding zero. Without F3 a gain is extra
parameters or extra optimisation, not repetition.

**F4, the duplicate guard.** F1 holds on the distinct sensors, not only on the duplicated columns the released arrays
contain.

| verdict | condition | what it means |
| --- | --- | --- |
| **ALIVE** | F1, F2, F3 (and F4) hold | worth the full protocol |
| **DEAD** | F1 fails | the rule stays a measurement finding; the model claim is dropped, not argued around |
| **FAILS THE GUARD** | F1 holds, F2 fails | it buys the silent cells by losing the ones the rule gets right |
| **RULE-EQUIVALENT** | F1 holds, F3 fails | a blind head with the same capacity does as well |
| **DUPLICATE ARTEFACT** | F1 holds, F3 holds, F4 fails | the gain lives on the released arrays' duplicated sensors |
| **INCOMPLETE** | F1 holds, F2 holds, F3 not run | the capacity control was not trained, so nothing is attributable |

**Signal versus result.** One seed at sixty epochs is a **signal**: a direction check on F1 whose MAE is never quoted.
A **result** is the released protocol at three seeds. The report labels its own output `SIGNAL` until then, and the
label takes its epoch count and seed from the run's own `metadata.json`, not from the config file the caller typed.

**F1 is not a paired difference.** The two arms start from identical backbone weights under one seed, but building the
gate head consumes the global RNG, so the two runs draw different dropout masks from the first forward pass onward.
Same seed, same data, gate exactly shut: the base arm and the arm's backbone reached validation MAE 94.31 and 92.17
after one epoch on a synthetic fixture. F1 is therefore a difference between two separately trained runs, and the seed
count has to absorb that initialisation noise (~2 MAE on that fixture) on top of the seed-to-seed spread.

## 3. The design pass: six ways to put repetition inside the model

Each was judged on what it costs, whether a gain is attributable to the mechanism rather than to capacity or the
trunk, whether it can act where the rule is silent, and whether it can be guarded where the rule is right.

**A. Match indicators as extra input channels.** Append the twelve per-step match indicators (or their soft distance)
as a second input channel. *Cost:* almost nothing, 64 rows on the input projection. *Rejected as primary:* the change
is in the trunk, so a gain reads "the trunk had more input" and a null reads "the trunk ignored it", and it cannot
enforce F2 because nothing in it decides when to substitute. Kept as a cheap later ablation.

**B. A learned attention bias over the lag axis.** Twelve lagged tokens beside the twelve past steps, with a learned
bias over that axis. *Cost:* the released head is a fixed projection of 9,228 parameters; a read over 24 tokens is a
new head of tens of thousands and roughly doubles the head's cost. *Rejected:* a gain is then attributable to the
replaced head, and F2 is unstatable because the arm reweights a representation rather than substituting a value.

**C. A per-node gate on a similarity score.** One weight per sensor, monotone in how similar the window is to the
window one lag earlier. *Cost:* 2N parameters, the cheapest real option, fully interpretable. *Rejected as primary:*
it is the rule with a sigmoid — blind to the model's own forecast, so it cannot decide "the week-earlier value beats
me here". Kept as the `rewind_sim` ablation, which measures what the self-judgment is worth.

**D. A learned gate fitted post hoc on saved predictions.** Features from the window and the lagged window, a
per-horizon logistic blend, fitted on validation with the backbone frozen. *Cost:* minutes of CPU, no backbone
training. *Rejected as the deliverable:* the backbone never sees the evidence and never adapts, so it is still a
function of a saved prediction file. Kept as the reference REWIND must beat.

**E. A quantile head with abstention.** Nine quantiles per horizon behind a zero-initialised gate. *Cost:* ~1.4K
parameters plus a pinball loss and a CRPS path. *Rejected:* its objective is calibration, not substitution: it
answers "how uncertain is this cell", not "is last week's value better than my forecast here".

**F. Chosen: a per-cell, per-horizon learned substitution weight, trained jointly with the backbone.** Section 4.

| | F (chosen) | A | B | C | D | E |
| --- | --- | --- | --- | --- | --- | --- |
| mechanism parameters | 392 | 64 | ~20–40K | 340 | ~2.5K | ~1.4K |
| extra compute per step | <1% | ~4% | ~100% of head | <1% | none at train time | ~5% |
| attributable to the mechanism | yes (zero init, blind control) | no | no | yes | yes, but post hoc | partly |
| acts where the rule is silent | yes | maybe | maybe | weakly | yes | no |
| can be guarded on the rule's cells | yes | no | no | yes | yes | no |
| is the model's own decision | yes | no | partly | no | no | no |

## 4. The mechanism, precisely

For each (window *i*, horizon *h*, sensor *n*):

```
w   = tanh(z) * 1[v != 0] * ramp(epoch)
out = y + w * (v - y)
```

`w` is in (−1, 1). Negative is allowed and is not a bug: a gate that has learned a repetition is misleading should
move away from it, which no rule can do. `1[v != 0]` because a zero in these arrays is missing, not a value.

**The evidence**, ten features per (window, sensor), from the two windows (both ending at the forecast origin) and
from buffers fitted on the training split: exact match, match fraction, number of matching steps, mean and maximum
deviation in the sensor's own spread, the lagged window's dispersion, the recent match rate over the last day (causal),
the per-sensor copy propensity over the training split, the fraction of frozen consecutive pairs, and the level.

**The head.** One shared `tanh` encoder (10 → 16), then twelve readouts, one per horizon, each adding its own
coefficient on `disagree = (y - v) / node_scale`. 392 parameters against 486,286 in the backbone at PeMS08 shapes:
0.08%.

**Initialisation.** Readout weights and biases exactly zero, so `w = 0` and the model returns the backbone's forecast
bit for bit. `tests/test_identity.py` asserts it.

**The objective.**

```
loss = Huber(out, target)                                   the loop's own
     + 1.0 * BCE(z, 1[|v - target| < |y - target|])         the gate's own decision, relabelled every step
     + 0.05 * mean(w^2)                                     a ridge, so opening costs something
```

**The schedule.** The gate is held exactly shut for the first seven epochs and ramps open over the next six, so at
the end of epoch six its weight is still exactly zero and any movement there is an alarm rather than a schedule.

## 5. The one thing the first build got wrong, measured

The first version trained the gate only through the blend, with `tanh` and no schedule. On the synthetic fixture in
`tests/conftest.py` (a third of the sensors repeat exactly at the lag, a third carry a cycle whose period does not
divide the lag, a third do not repeat), ten epochs produced:

```
gate weight on the repeating sensors   1.000
gate weight on the ordinary sensors    1.000
```

It saturated at 1 everywhere. The mechanism is a positive feedback loop: early in training the backbone is worse than
the lagged value nearly everywhere, so the gate opens, the backbone's own gradient is scaled by `(1 - w)` and stalls,
and `tanh` at saturation has no gradient left to pull the gate back. A run that ends this way is hours of GPU for
persistence with extra steps.

Two changes fixed it, and both are in the model: the gate's own decision objective, which gives it a well-conditioned
gradient that does not vanish when the blend saturates, and the warmup ramp. The same fixture after the fix:

```
gate weight on the repeating sensors   0.996
gate weight on the ordinary sensors    0.399
REWIND test MAE 7.60   vs   backbone test MAE 24.37
```

That is a wiring proof on synthetic data, not evidence about PeMS. Both directions are kept as tests: the shipped
configuration must separate the sensors without saturating, and the ablation (no decision term, no warmup) must still
be measurably less selective, so this section cannot go stale without a test failing.

## 6. Where it lives

```
src/main.py                  the entry point: one arm, one config, one run directory
src/module/DSTFGCN.py        the backbone (with spatial_block.py, temporal_block.py, linear_block.py)
src/module/REWIND.py         the model
src/utils/engine.py          the trainer and the arm registry
src/utils/util.py            data, batches, scaler, metrics, bootstrap
src/utils/pre_process_data.py  the released array and graph -> the three split files
src/utils/report.py          the falsifier
src/utils/oracle_tilt.py     the pre-run upper bound on input-modulated temporal graphs
src/utils/artifacts.py       the run directory: config, metadata, history, checkpoints, predictions, status
tests/                       identity, evidence, causality, learning (the saturation guard), report, no-borrowed-code
docs/PROVENANCE.md     what the backbone is, what it was taken from, and what was deliberately not taken
```

Every arm goes through the same loop, the same splits, the same scalers, the same checkpoint rule and the same
metrics. An arm that declares none of the new batch flags gets exactly the batch the baseline gets.

## 7. What the tests prove, and what they do not

`python3 -m pytest tests -q`: 43 tests, about a minute, no data, no GPU.

Proved: the model is the backbone bit for bit at epoch 0; the evidence separates an exact repeat from a near repeat
from an ordinary window; nothing reads the future; the shipped configuration learns where the repetition is without
saturating and beats the backbone it was trained with; the ablation is measurably less selective; the report's
comparisons and the rule's masks are arithmetically right; the backbone imports nothing from outside the standard
library, torch, numpy and this repository.

Not proved: anything about PeMS, any MAE, any verdict.

## 8. Cost (estimate, not a measurement of a real run)

At PeMS08 shapes on one CPU core the model takes about 0.21 s per sample per step, and the gate's overhead is inside
the noise (<1%). The companion repository's recorded PeMS04 run took 6.65 minutes per epoch at 307 nodes on a T4, which
puts an epoch at 170 nodes at roughly 3.5–4 minutes. That gives about four hours per arm at sixty epochs, seven to
eight for the base-plus-REWIND pair, eleven to twelve with the blind control, and about eighteen to twenty hours per
arm at the released 300-epoch protocol. These are estimates; the training loop prints the measured time per epoch, and
the first epoch is the number to trust.

**What the whole protocol costs, and what that means for a quota.** The falsifier needs four arms, and a result needs
three seeds of each: twelve runs. At the eighteen to twenty hours an arm takes here, that is **216 to 240 GPU-hours**,
which is five to six weeks at thirty GPU-hours a week. That is the number to look at before choosing a design, because
it decides whether a question is affordable at all: a design whose answer costs six weeks has to be worth six weeks,
and the sixty-epoch pair in section 9 exists so that the first answer costs two runs rather than twelve.

Two numbers in this section disagree and the disagreement is not resolved here. The 6.65 minutes per epoch above is
from a companion run whose configuration this document does not record; the project's dated December log records
348.2 minutes for a 300-epoch PeMS04 run, which is **69.6 seconds per epoch**, a factor of 5.7 apart. Both are quoted
as measurements, both cannot price the same protocol, and until the slower one is identified with its configuration
the honest reading is that this section is an upper bound. The first real run's `history.jsonl` settles it, which is
why every run records its own seconds per epoch.

## 9. The run plan

```bash
python src/utils/pre_process_data.py --dataset PEMS08 --config config/PEMS08.json
python src/main.py --config_path config/PEMS08.json --arm base       --epochs 60
python src/main.py --config_path config/PEMS08.json --arm rewind  --epochs 60
python src/main.py --config_path config/PEMS08.json --arm rewind_blind --epochs 60
python src/utils/report.py --config_path config/PEMS08.json --arm-run save/rewind-* --base-run save/base-* --blind-run save/rewind_blind-*
```

Kill rules, written now:

* **After epoch 1**, check the measured seconds per epoch against the estimate. Above ten minutes, stop and find out
  why before spending the night.
* **After epoch 6**, the gate must still be shut (weight exactly zero). If it has opened, the schedule is wrong, the
  saturation failure is back, and the run should stop rather than continue: a long run will not fix it.
* **At the end**, F1 decides. If its interval covers zero, the answer is DEAD. No re-running with a different
  threshold, no post-hoc cell selection.
* **If F2 fails but F1 holds**, the mechanism buys the blind spot at the price of the rule's own cells; the next step
  is a stronger ridge or a longer warmup, decided before looking at the test split.

## 10. What would make me abandon it

* F1 dead at three seeds: the rule's blind spot is not where a learned decision can help.
* F1 alive but F3 dead: the gain is the extra parameters, and a blind head of the same size is the honest model.
* F1 alive but F4 dead: the gain lives on duplicated sensors, which is an artefact of the released arrays.

None of those is a wasted night if it arrives at the first seed: the point of the sixty-epoch pair is to buy that
answer for a few GPU hours instead of a week's quota.
