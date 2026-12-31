# A design for input-modulated temporal graphs, and the argument for not building it yet

Status, 31 December 2026. **Design only. No code, no run, no claim.** Written to be decided on before anything is
spent. The recommendation is in section 0 and it is a qualified no until one cheap measurement says otherwise.

---

## 0. The recommendation, first

**Do not build it until the oracle test in section 4 is run, and do not run the oracle test until a trained base model
exists.** The oracle test costs CPU only, reuses a base run we need anyway, and bounds the entire family of mechanisms
this design describes. If the bound is below the falsifier's threshold, the mechanism is dead before it costs a GPU
hour, and the honest answer to "does the calendar get anything wrong that the input could correct" is "not measurably".

**The oracle is prepared and unrun.** `oracle_tilt.py` implements it: it takes a finished base run, wraps every
temporal graph's `logits` without editing the backbone, sweeps a grid of (direction, strength) tilts over a split, and
writes `oracle_tilt.json` with the gain, its paired day-block interval, the share of windows improved, the direction
and strength each window chose, and a verdict against the 0.10 / 0.15 thresholds below. It refuses to run without a
trained checkpoint and refuses any arm other than `base`, because an oracle over an untrained model measures the
model's garbage rather than the calendar's blind spot. `tests/test_oracle_tilt.py` checks the harness and both refusals
on the synthetic fixture. It has never been run on real data, and the numbers in that test are meaningless by
construction.

**The dependency, stated so nobody plans around it.** The oracle needs a trained base model at the released
configuration, and **there is none**. The parity run is built and unstarted: Colab's GPU allowance is spent and
Kaggle's logins are refused. That one run is the gate for three things at once — the baseline the paper needs, the
gate's number, and this oracle. Until it exists, the oracle cannot produce a number, and this document's recommendation
is a recommendation and not a finding.

My prior, stated so it can be checked against the outcome: **I expect the oracle bound to be small, between 0.02 and
0.10 MAE, and I expect the mechanism to fail the falsifier.** The reasons are in section 2 and they are evidence, not
taste. If the oracle says otherwise, the design below is ready to build.

---

## 1. The mechanism, precisely

**What exists.** The temporal graph is one learned matrix per weekly slot: for slot `phi` the model forms

```
L[b, n, t, s] = sum_{h,l,j,k} core[h,l,j,k] * w_t[phi[b], h] * w_n[n, l] * w_s[t, j] * w_e[s, k]
A[b, n, :, :] = softmax_s(relu(L[b, n, :, :]))
out[b, n, w, :] = sum_l A[b, n, l, w] * x[b, n, l, :]
```

`core` is 10x10x4x4, `w_t` is 2016x10, `w_n` is Nx10, `w_s` and `w_e` are 12x4. The only thing that selects the matrix
is `phi`, the weekly slot. Two windows at the same phase of the week on different weeks get the identical graph, and
nothing about the road that day enters it. Across the seven generators (six independent blocks plus the shared one)
that is about 141K parameters of pure calendar.

**The modulation.** Add one rank-1, input-conditioned, zero-initialised term to the logits, before the softmax:

```
p[b, n] = mean_t ( x[b, n, t] )                       one number per window per sensor, from the input window
u[b, n] = tanh(a * p[b, n] + c)                       a scalar gain, a and c learned (2 parameters)
V[t, s] = v_src[t] * v_dst[s]                         two learned 12-vectors (24 parameters)
L' = L + alpha * u[b, n] * V[t, s]                    alpha a learned scalar, initialised at exactly 0 (1 parameter)
```

**27 parameters**, applied once in the shared generator. At `alpha = 0` the term is exactly zero, so the model is the
released one bit for bit at initialisation, and every later difference is the modulation's. The softmax keeps it
bounded: the tilt can only move attention between the twelve steps, never add energy.

**Where it enters, as a diff.** `model/modulation.py`, a subclass `ModulatedTemporalGraph(TemporalGraph)` that
overrides `logits` and reads the pooled window from an attribute a forward-pre-hook on the block sets. Installed by
`install_modulation(backbone, config)` at build time. The vendored backbone file is not edited, so its pin still holds;
the cost of that choice is a hook instead of an argument, which is worth paying only while the backbone is still
vendored — after the swap to our own implementation it becomes a plain argument.

**What it is a function of, and what it deliberately is not.** One scalar per (window, sensor): the window's mean
level. Not the slot, not the time of day, not the target. Level is the cheapest observable that separates the two
regimes that matter (free flow, congested), and using one number is what keeps the term small enough to defend. A
richer input (twelve steps, or the deviation from the calendar) is a different and larger mechanism; section 6 says
what it would cost and why it is out of scope here.

---

## 2. Why it might help, in terms of the data, and why I doubt it

**The claim it would have to make.** At Tuesday 08:00 the slot graph says which of the twelve past steps to mix and how
much. That is a statement about the average Tuesday 08:00. It is wrong in a specific way: the temporal autocorrelation
of flow changes with the regime. In free flow the series is nearly a random walk around the profile, so the recent
steps carry most of the information; in congestion it is smooth and slow, so older steps carry relatively more. If the
slot graph is fitted across both regimes, it sits between them, and the input's level is exactly the variable that says
which side of the average this window is on. That is a real, testable story about the data.

**Why I doubt it anyway, from this project's own measurements.**

* The calendar is not an accident: the day-by-hour profile explains 94.8% of the variance on PeMS08, and the calendar
  share of reducible error is 0.477 at a twelve-step horizon. A structure that already carries half the reducible
  error is not obviously leaving much on the table for a 27-parameter tilt.
* We have already tried to condition on the deviation from the calendar, twice. EXCAL, which replaced the slot table
  with a smooth prior plus a deviation-driven router, lost by about 1.7 MAE; the redesigned CALEX produced four ties
  and four reviewers called it unpromising. Those were bigger mechanisms than this one, aimed at the same hypothesis.
* The model is not blind to input on the spatial axis: the dynamic graph already reads the diffused tensor, and the
  measurement that made us doubt the "dynamic" graph was that the authors' saved version is rank-1 with 0.92-0.99 of
  its energy in one component. Input-dependence that collapses to one component is what a slot table would look like
  if you asked it to be dynamic.
* The one clean number on the other side is theirs: replacing the temporal graph with input-dependent attention cost
  1.6 MAE. That is evidence about a *replacement*, not about a modulation (section 3), but it is not encouraging.

**The honest summary.** There is a mechanism-shaped story, and the project's own measurements point away from it. That
combination is exactly when an oracle test is worth more than an argument.

---

## 3. What they already tried, and why this is not that

Their Table 7 reports 15.05 against 13.45 when the temporal graph is replaced by input-dependent attention.

**Why that experiment is not this one.** A replacement removes the 2016-slot calendar and asks a learned attention to
reconstruct whatever structure the data has, from scratch, with the same capacity. It answers "is a slot table better
than input attention as the *sole* mechanism for temporal mixing" — and the answer is yes, by 1.6 MAE, which is
evidence that the calendar is worth more than an input-driven alternative, not that input carries nothing.

A modulation keeps the calendar as the base matrix and adds a bounded, zero-initialised tilt on top. At initialisation
it is their model; the comparison is base against base-plus-tilt at effectively the same capacity; and the question is
narrower and better posed: *does the input carry information the calendar is missing, given that the calendar is
already there?* That question has not been asked by their table, and it is the one worth asking.

**The risk that this is that experiment in disguise.** If the tilt learns to depend on the slot rather than on the
input, the arm degenerates into a re-fitted calendar and the gain is capacity. The guard is a second arm with the same
parameters whose input is permuted across windows within a batch: capacity-identical, information-free. Without that
arm I would not believe a positive result, and the design includes it.

---

## 4. The falsifier

**Step 0, the oracle test (CPU only, no GPU).** With a trained base model, for each validation window search a grid of
tilts `alpha * u` over the *observed* level and keep, per window, the tilt that minimises that window's error. This is
an oracle: it knows the target. It therefore upper-bounds every learned function of the same one-dimensional input, and
with the grid it also upper-bounds every learned scalar gain. Report the mean gain over the validation split, with the
same paired day-block bootstrap we use everywhere.

* If the oracle gain is **below 0.10 MAE**, stop. No mechanism of this family can pass the real falsifier, and the
  answer to the question is no.
* If it is **above 0.15**, build it: the family has room and the question is whether a 27-parameter learned gain can
  find it.
* Between 0.10 and 0.15, it is a judgement call and I would want it run at 60 epochs as a screen.

Cost: one trained base model (which the parity baseline already is) and a CPU sweep. No GPU.

**Step 1, the real falsifier.** At the released protocol, PeMS08, three seeds, paired by seed and window:

* **Keep** if the modulation arm's MAE is lower than the base arm's by **at least 0.10 MAE** on the mean of the three
  seeds, with the paired day-block interval excluding zero, **and** the sign repeats on PeMS04.
* **Drop** if the interval covers zero, or the mean difference is worse than −0.03 MAE.
* **Drop** if the gain disappears against the permuted-input control (the capacity-matched arm above): that means it is
  capacity, not input.

Why 0.10 and not "better": the measured seed standard deviation on this backbone is 0.066, so a three-seed paired
difference has a standard error near 0.038, and 0.10 is about 2.6 standard errors — the smallest number this design can
defend. The field's published gaps are 0.1 to 0.4, so anything below 0.10 is inside the noise this project has already
documented, and claiming it would be the mistake we spent December correcting.

---

## 5. Cost

| item | value |
| --- | --- |
| parameters | 27 (one shared generator); 189 if applied in all seven, which I would not do |
| extra compute per step | below 1%: one scalar per node, one rank-1 add on a 12x12 logit matrix |
| 60 epochs, one arm, one seed | about 3.5-4 h on a T4 (estimate, from the project's measured per-epoch time) |
| 300 epochs, one arm, one seed | about 18-20 h |
| the screen (60 epochs, base + arm) | 7-8 h |
| the full test (300 epochs, 3 seeds, arm only) | about 55-60 h, i.e. two weeks of the current quota, because the base seeds are needed anyway and are not this mechanism's cost |

**Can it be tested at 60 epochs for a quarter of the price?** As a *screen*, yes, with a different threshold: at 60
epochs both arms are undertrained, and undertrained models overstate input-dependence (there is more headroom for any
input-driven correction to help), so a 60-epoch positive is not evidence and a 60-epoch gain below 0.05 is strong enough
to stop. The screen's job is to kill, not to keep: 8 GPU hours to avoid 110.

---

## 6. What is deliberately out of scope

* **A richer input.** Twelve steps, or the deviation from the calendar, would make the mechanism bigger and less
  defensible, and the project has already run the deviation-driven version twice and lost. If the oracle test says the
  one-scalar family has room, a richer input is the natural follow-up; if it does not, a richer input is a bigger
  version of a dead idea.
* **Touching the gate.** The two mechanisms stay separable: this arm is `base + modulation` with no gate at all, so a
  gain cannot be the gate's and a loss cannot be blamed on it.
* **Per-sensor gains.** `u` is already per (window, sensor); adding per-sensor learned parameters would double the
  capacity and make the control harder to match.

---

## 7. The negative result, written before the measurement

If the oracle comes back below 0.10, this is the sentence the paper gets, and it is worth having written now:

> The weekly slot graph is not measurably wrong in a way the input window can correct. A tilt of the temporal graph's
> logits chosen per window with the target in hand — an upper bound on any learned tilt of that shape — recovers less
> than a tenth of a MAE point on PeMS08, below what this study can distinguish from seed noise. We report this rather
> than a mechanism: the calendar's limitation is real in principle and negligible in measurement.

Status: **not yet measured.** The sentence is written, the script that would produce the number exists and is tested,
and neither is a result. When the oracle runs, the sentence either stands with its number attached or is replaced by
the build decision in section 4 — and the difference between those two outcomes is the difference between a paper that
looked and a paper that asserted.

## 8. What I would need before building

1. A trained base model at the released configuration (the parity run).
2. The oracle sweep, run and reported with its interval.
3. A decision from you on the 0.10-0.15 band, if the oracle lands there.

If the oracle says no, the answer to "should the calendar be modulated" is no, and the repository says so in one
sentence with the measurement behind it. That is a better outcome than a mechanism nobody can defend.
