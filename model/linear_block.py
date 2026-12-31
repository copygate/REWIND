"""The linear transformation block, Section 4.4.

Taken verbatim from the measurement repository's r2 tree, which is the tree the parity run executes, and split into
this repository's layout; the classes are unchanged apart from the two fidelity corrections recorded in
docs/PROVENANCE.md.
"""
import math

import torch
from torch import nn


class LinearBlock(nn.Module):
    """Feature transformation of the block's input, Eq. 11: Z_lin = FC(X)."""

    def __init__(self, channels):
        super().__init__()
        self.fc = nn.Linear(channels, channels)

    def forward(self, x):
        return self.fc(x)
