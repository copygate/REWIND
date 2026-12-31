"""The linear transformation block, Section 4.4."""
import torch
from torch import nn


class LinearBlock(nn.Module):
    """Feature transformation of the block's input, Eq. 11: Z_lin = FC(X)."""

    def __init__(self, channels):
        super().__init__()
        self.fc = nn.Linear(channels, channels)

    def forward(self, x):
        return self.fc(x)
