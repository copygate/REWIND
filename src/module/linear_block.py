"""The linear transformation block, Section 4.4.

Taken from our framework repository's backbone at commit 3a1acca307a1c54913212feeb6be75c1758e4f09 and split into this
repository's layout; the classes are unchanged apart from the two fidelity corrections in docs/PROVENANCE.md.
"""
import math

import torch
from torch import nn


class LinearBlock(nn.Module):
    """Feature transformation of the block's input, Eq. 11: Z_lin = FC(X)."""

    def __init__(self, feature_width):
        super().__init__()
        self.projection = nn.Linear(feature_width, feature_width)

    def forward(self, x):
        return self.projection(x)

