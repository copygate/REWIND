# Provenance of the backbone

**The code in `src/module/` is ours.** It is a from-scratch reimplementation of the architecture described by Pan et al.,
*Neural Networks* 201 (2026) 108989, written from the paper's method section. No line of the authors' code is copied,
vendored, imported or called: the architecture is cited, the code is not borrowed. `tests/test_no_borrowed_code.py`
enforces that, it fails on any import edge out of `src/module/` into anything that is not the standard library, torch,
numpy or this repository, and it fails if a `vendor` directory ever reappears.

## Where it came from

Taken from our framework repository's own implementation at commit
`3a1acca307a1c54913212feeb6be75c1758e4f09` and split into this repository's layout (`src/module/DSTFGCN.py`,
`temporal_block.py`, `spatial_block.py`, `linear_block.py`). The classes are unchanged apart from the two corrections
below. **486,286 parameters** at PeMS08 (48 channels, 6 layers, 170 nodes).

## The two backbones are one implementation, and that is proven rather than inspected

The framework repository holds two exports of the same implementation, the r2 tree, which the parity run executes, and
`cg2/baseline` at `3a1acca`, which is what this repository carries. They were ported into each other in a single
process, and the result:

* **486,286 parameters in both**, and the `state_dict` key sets are identical: nothing on one side only;
* six keys differ in shape, all of them `unused_residual_convs.N.weight`, `Conv1d` against `Conv2d` on the unused module the
  release registers and never applies, with the same element count;
* after reshaping those six, `load_state_dict(strict=True)` matches every key and the two models produce
  **bit-identical outputs** on 24 real PeMS08 windows at two different slot sets (`torch.equal` true);
* and the three places where a clean port could still hide a difference agree: `init_std`, dropout placement, and the
  pooling order.

So the two differ by additions only, and the additions are inert at their defaults. The published tree carries the one
that also carries the config switch, because a reader who wants the paper's Eq. 7 reading should be able to ask for it;
nothing in the default path depends on that switch.

## The two fidelity corrections, made before any run

Both correct our code towards the released implementation. They are ours, they are stated as corrections, and they are
the only places where `src/module/` differs from the commit above.

| where | before | after | why |
| --- | --- | --- | --- |
| `TemporalGraph.__init__` | `initial_std=0.5` | `initial_std=1.0` | the released implementation initialises the temporal graph's factors at 1.0, and matching the release is the point of this backbone. The class docstring keeps its measurement of what 1.0 costs at initialisation, because a correction should carry its price |
| `DSTFBlock.forward` | dropout on the spatial branch only | dropout on the temporal branch too | the release applies it to both |

## What was deliberately not taken

The framework repository also carries a `scaler.py` that fits on the raw training rows (229.661263 / 145.641558). This
repository does not use it: our scaler is the released convention, fitted on the stacked training windows, computed by
`src/utils/pre_process_data.py` and recorded in `data/<DS>/scaler.json`. A backbone that arrived carrying the other convention
would put a 0.338 shift in the mean exactly where nobody would look for it.

Its `tests/test_weight_port.py` is not here either: it loads a released checkpoint to test weight compatibility, and we
ship no released checkpoint. The port result above is the part of that test worth keeping, and it is recorded here as a
measurement rather than shipped as a test that cannot run.

Its training path is not here either, including the `released` and `ours` presets, whose `ours` is the small
configuration a development run used. This repository has one configuration per dataset in `config/`, at the released
numbers, and no preset that could quietly stand in for them.

## The architecture stands on published work, and it is named

The diffusion convolution is Li et al. (2017), the causal temporal convolution is Bai et al. (2018) with the gated
activation of Wu et al. (2019), and the periodic temporal graph is the paper's own Eq. 4. A reader who wants to check
our reading against theirs has the citation for each piece in the module that implements it.

## Identifiers, and why the state dict keys changed

Every identifier in this repository was rewritten to a name that states what it is (the full table is
`docs/RENAME.md`). It was a rename and nothing else: `tests/test_rename_preserves_structure.py` reads the tree before
the rewrite and the tree after it straight out of git (`011a75c^` and `011a75c`), parses every file present on both
sides, replaces every identifier with one placeholder and compares the two. Operators, constants, defaults, argument
order, docstrings and the structure of every statement are identical; only names moved. Because the "before" side is
history rather than a checked-in file, the proof cannot be satisfied by editing a baseline.

Two consequences worth stating rather than discovering:

* **`nn.Module` attribute names are `state_dict` keys, and they changed.** A checkpoint saved before the rename does
  not load into this tree: the parameter names differ (`residual_convs` is now `unused_residual_convs`, `head` is
  `output_projection`, `tcn` is `temporal_conv`, `fc` is `projection`, and so on). Nothing is lost, because this
  repository ships no released checkpoint; a run directory from before the rename keeps its own predictions, which
  is what `src/utils/report.py` scores.
* **The buffer names changed too**, for the same reason: `RepeatEvidence` registers `recent_match_rate` and
  `buffers_fitted` where it used to register `recent_rate` and `fitted`, and the names in `REWIND.prepare`'s freeze
  list changed with them.

The paper's symbols were kept: `d_s`, `d_t`, `K`, `L`, `T`, the Tucker rank letters `H, L, J, K` and the factor
names `w_t, w_n, w_s, w_e`, because the code has to read against the paper a reader is holding. The tensor-shape
letters `B, N, T, d, C, H` were kept for the same reason at the smaller scale: every docstring in `src/module/` defines
them at first use, and a docstring that says `(B, N, T, d)` over a parameter called `block_input` would be worse
documentation than the letter is.

## The textual check, and what it measured

`tests/test_no_borrowed_code.py` checks the structural part of the claim above: no vendored directory, no import edge
out of `src/module/`, no reference to the authors' repository. None of those can catch code copied into a file with the
names changed, and a check that could needs the release itself, which is deliberately not shipped here.

`scripts/provenance_check.py` is that check, and it runs from a clone of the release:

```bash
python3 scripts/provenance_check.py --fetch
python3 scripts/provenance_check.py --upstream /path/to/DSTFGCN --json
```

It normalises both sides identically (comments cut at the first `#`, whitespace inside a line collapsed, blank lines
and lines shorter than twelve characters dropped), compares every `.py` file on each side against every file here,
prints the counts and every shared line with the file it came from, and exits non-zero if a shared line is not in the
explicit whitelist of language boilerplate at the top of the script.

**Measured 31 December 2026** against `github.com/SYLan2019/DSTFGCN` at its default branch: 12 `.py` files and 638
normalised lines upstream, 32 files and 2,903 lines here, **21 lines on both sides**. Eleven are whitelisted
boilerplate (library imports, `super().__init__()`, the four statements of a training step, the entry-point guard).
The other ten are listed by the script on every run. Six are language or framework boilerplate that the whitelist
does not happen to carry (`def forward(self, x):`, `with torch.no_grad():`, `parser = argparse.ArgumentParser()`,
`from pathlib import Path`, `outputs = []`, `class DSTFGCN(nn.Module):`). Four are interface names this repository
shares on purpose, because it is laid out in the published repository's shape: `def metric(pred, real):`,
`def get_iterator(self):`, `def __init__(self, mean, std):` and `engine.scheduler.step()`.

No line of the authors' model logic, data pipeline or evaluation appears on both sides. The ten lines are names and
skeletons; the whitelist was left short so that a reader sees them rather than a zero.
