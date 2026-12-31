# Provenance of the backbone

**The code in `model/` is ours.** It is a from-scratch reimplementation of the architecture described by Pan et al.,
*Neural Networks* 201 (2026) 108989, written from the paper's method section. No line of the authors' code is copied,
vendored, imported or called: the architecture is cited, the code is not borrowed. `tests/test_no_borrowed_code.py`
enforces that — it fails on any import edge out of `model/` into anything that is not the standard library, torch,
numpy or this repository, and it fails if a `vendor` directory ever reappears.

**Where it came from.** The backbone was taken on 31 December 2026 from our framework repository's own implementation
at commit `3a1acca307a1c54913212feeb6be75c1758e4f09`, and split into this repository's layout (`model/DSTFGCN.py`,
`temporal_block.py`, `spatial_block.py`, `linear_block.py`). The classes are unchanged from that commit; only the module
boundaries moved, so the geometry is the one the parity run measures: **486,286 parameters** at PeMS08
(48 channels, 6 layers, 170 nodes).

**What that implementation decides, where the paper is silent.** Each module names the equation it implements and, where
the paper does not fix a value, says what was chosen and why. Two of those decisions are worth naming here because they
are visible in the numbers:

* the dynamic graph generator reads the **diffusion output** by default, which is the released operator; the paper's
  Eq. 7 reading (generator input taken from the block input) is selectable with `graph_generator_input: "input"`, and
  the default does not move so that no existing number changes meaning;
* `residual_convs` are registered as the released model registers them (`Conv2d`, one per layer) although the forward
  pass never calls them. They contribute no output and no gradient, and they are what makes the count 486,286 rather
  than 472,174: a reproduction whose count is short by 14,112 is not the released model. That they do no work is a
  claim for the paper, not a number to ship in the artefact.

**What was deliberately not taken.** The framework repository also carries its own `scaler.py`, which fits on the raw
training rows (229.661263 / 145.641558). This repository does not use it: our scaler is the released convention, fitted
on the stacked training windows, and it is computed by `pre_process_data.py` and recorded in `data/<DS>/scaler.json`.
A backbone that arrived carrying the other convention would put a 0.338 shift in the mean exactly where nobody would
look for it. Nothing from that file is here.

**The architecture stands on published work, and it is named.** The diffusion convolution is Li et al. (2017), the
causal temporal convolution is Bai et al. (2018) with the gated activation of Wu et al. (2019), and the periodic
temporal graph is the paper's own Eq. 4. A reader who wants to check our reading against theirs has the citation for
each piece in the module that implements it.

**What the vendored copy was, and why it is gone.** Until 31 December 2026 this repository carried a copy of the same
implementation under `vendor/`, with a hash pin and a drift test, because it was scaffolding while the model was being
built. The framework's requirement is that the framework be ours end to end, so the copy, its pin and its test are
removed and the implementation stands on its own in `model/`.
