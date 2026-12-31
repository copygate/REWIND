"""A reimplementation from the paper, disambiguated against the released code at a pinned commit.

Written from the paper's method section (Pan et al., Neural Networks 201, 2026, 108989, Section 4). Where the
paper is silent the released implementation was read, at commit 85d8659 of the authors' repository, and the
choice recorded in `docs/backbone-defaults.md` with the file and line it comes from. No code from that
repository is copied, vendored, imported or called: the architecture is cited, the code is ours, MIT, like the
rest of this repository. Each module names the equation it implements, so a reader can check our reading
against the paper, and says where the paper is silent and what was decided instead.
"""
from .model import DSTFGCN, BackboneConfig   # noqa: F401
