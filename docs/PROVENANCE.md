# Provenance of the backbone

**The code in `model/` is ours.** It is a from-scratch reimplementation of the architecture described by Pan et al.,
*Neural Networks* 201 (2026) 108989, written from the paper's method section. No line of the authors' code is copied,
vendored, imported or called: the architecture is cited, the code is not borrowed. `tests/test_no_borrowed_code.py`
enforces that — it fails on any import edge out of `model/` into anything that is not the standard library, torch,
numpy or this repository, and it fails if a `vendor` directory ever reappears.

**Where the paper is silent, the choice is recorded rather than invented.** Each module names the equation it
implements and, where the paper does not fix a value, says what was chosen and why (`docs/DESIGN.md`, and the
docstrings in `model/`). Two of those choices are fidelity corrections rather than preferences, and both are ours:

* the initialisation scale of the temporal graph's factors is set so the adjacency starts with structure rather than
  numerically uniform (the measurement is in the `TemporalGraph` docstring);
* dropout is applied on the temporal branch as well as the spatial one.

They are corrections to our code, not borrowings from anyone's.

**The architecture stands on published work, and it is named.** The diffusion convolution is Li et al. (2017), the
causal temporal convolution is Bai et al. (2018) with the gated activation of Wu et al. (2019), and the periodic
temporal graph is the paper's own Eq. 4. A reader who wants to check our reading against theirs has the citation for
each piece in the module that implements it.

**What the vendored copy was, and why it is gone.** Until 31 December 2026 this repository carried a copy of the same
implementation under `vendor/`, with a hash pin and a drift test, because it was scaffolding while the model was being
built. The framework's requirement is that the framework be ours end to end, so the copy, its pin and its test are
removed and the implementation stands on its own in `model/`. The pin was never a licence: it was a record, and the
record of what this code is now lives in this file and in the tests.
