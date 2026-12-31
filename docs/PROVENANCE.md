# Provenance of the backbone

**The code in `model/` is ours.** It is a from-scratch reimplementation of the architecture described by Pan et al.,
*Neural Networks* 201 (2026) 108989, written from the paper's method section. No line of the authors' code is copied,
vendored, imported or called: the architecture is cited, the code is not borrowed. `tests/test_no_borrowed_code.py`
enforces that — it fails on any import edge out of `model/` into anything that is not the standard library, torch,
numpy or this repository, and it fails if a `vendor` directory ever reappears.

## Where it came from

Taken verbatim from the measurement framework's **r2 tree**, which is the tree the parity run executes, and split into
this repository's layout (`model/DSTFGCN.py`, `temporal_block.py`, `spatial_block.py`, `linear_block.py`). The classes
are unchanged apart from the two corrections below, so the geometry is the one the run measures: **486,286 parameters**
at PeMS08 (48 channels, 6 layers, 170 nodes).

Publishing the files that ran, rather than a second implementation that agrees with them at the defaults, is
deliberate: "inert at the defaults" is a claim a reader cannot check, and publishing the exact code removes the claim
instead of defending it.

## The two fidelity corrections, made before any run

Both correct our code towards the released implementation. They are ours, they are stated as corrections, and they are
the only places where `model/` differs from the r2 tree.

| where | before | after | why |
| --- | --- | --- | --- |
| `TemporalGraph.__init__` | `init_std=0.5` | `init_std=1.0` | the released implementation initialises the temporal graph's factors at 1.0; matching the release is the point of this backbone. The class docstring keeps its measurement of what 1.0 costs at initialisation (the adjacency saturates), because a correction should carry its price |
| `DSTFBlock.forward` | dropout on the spatial branch only | dropout on the temporal branch too | the release applies it to both |

## Why a second copy exists, and why it is not the one here

The framework repository also holds `cg2/baseline`, an export of the same implementation taken at
`3a1acca307a1c54913212feeb6be75c1758e4f09`. The two differ in four places, all inert at their defaults, and the next
person to find both should not think one is stale:

1. `cg2` adds a config field `graph_generator_input`, default `"diffused"`, selecting whether the dynamic graph
   generator reads the diffusion output (the released operator, which is what this tree does unconditionally) or the
   block input (the paper's Eq. 7). At the default the forward pass is the same computation.
2. `DynamicGraphConv.attention` there takes an `x=None` argument, used only by the `"input"` branch.
3. `residual_convs` is `Conv2d` there and `Conv1d` here: dead tensors either way, never called in the forward pass, the
   same parameter count (c*(c+1) per layer, 14,112 at 48 channels and 6 layers).
4. A docstring path.

Same classes, same shapes, same arithmetic at the defaults. This tree is the r2 one because the run is the r2 one.

## What was deliberately not taken

The framework repository also carries a `scaler.py` that fits on the raw training rows (229.661263 / 145.641558). This
repository does not use it: our scaler is the released convention, fitted on the stacked training windows, computed by
`pre_process_data.py` and recorded in `data/<DS>/scaler.json`. A backbone that arrived carrying the other convention
would put a 0.338 shift in the mean exactly where nobody would look for it.

Its `tests/test_weight_port.py` is not here either: it loads a released checkpoint to test weight compatibility, and we
ship no released checkpoint. If weight-portability becomes a claim of ours, it needs the checkpoint as a fixture with
its licence settled, which is a decision rather than a copy.

## The architecture stands on published work, and it is named

The diffusion convolution is Li et al. (2017), the causal temporal convolution is Bai et al. (2018) with the gated
activation of Wu et al. (2019), and the periodic temporal graph is the paper's own Eq. 4. A reader who wants to check
our reading against theirs has the citation for each piece in the module that implements it.
