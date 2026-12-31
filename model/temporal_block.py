"""Temporal blocks: the causal gated convolution and the temporal graph, Sections 4.2.1-4.2.2.

Taken verbatim from the measurement repository's r2 tree, which is the tree the parity run executes, and split into
this repository's layout; the classes are unchanged apart from the two fidelity corrections recorded in
docs/PROVENANCE.md.
"""
import math

import torch
from torch import nn


class TemporalConv(nn.Module):
    """The causal gated temporal convolution, Section 4.2.1.

    One causal convolution with kernel 2, left-padded by one step, split into a tanh filter and a sigmoid gate.
    The gated tanh*sigmoid activation is WaveNet's (van den Oord et al., 2016), adopted by Graph WaveNet
    (Wu et al., 2019); the paper cites Bai et al. (2018) for the TCN, whose activation is ReLU, so the
    attribution for the activation is not Bai's.

    The paper describes the convolution as dilated and does not say how many dilation levels a block has. The
    released implementation uses a single convolution at kernel 2 with no dilation and no residual inside the
    block, so this does too: a dilation stack here would be our invention, and it changes the receptive field
    the temporal graph sits on top of.
    """

    def __init__(self, channels, kernel_size=2):
        super().__init__()
        self.pad = kernel_size - 1
        self.filter = nn.Conv1d(channels, channels, kernel_size)
        self.gate = nn.Conv1d(channels, channels, kernel_size)

    def forward(self, x):
        """x: (B, d, T) -> (B, d, T)."""
        h = nn.functional.pad(x, (self.pad, 0))
        return torch.tanh(self.filter(h)) * torch.sigmoid(self.gate(h))


class TemporalGraph(nn.Module):
    """The periodic temporal graph, Eq. 4 and Algorithm 1.

    A_t = softmax(relu(k x1 w_t x2 w_n x3 w_s x4 w_e)), core k in R^{H x L x J x K}, factors w_t (Nt x H),
    w_n (N x L), w_s (T x J), w_e (T x K).

    Orientation, per Eq. 5: A[i, j] is the effect of time slot i on slot j, so the softmax is taken over the
    source axis i (dim=-2) and the convolution contracts over i.
    """

    def __init__(self, n_nodes, n_steps, n_slots=2016, rank=(10, 10, 4, 4), init_std=1.0):
        """init_std is chosen by measurement, not by habit: the adjacency is the product of four factors, so
        std=0.02 leaves it numerically uniform (entropy ln 12 = 2.485, exactly the uniform value) and the graph
        does nothing at initialisation. At 0.5 the initial adjacency has structure (entropy 2.195, max 0.93);
        at 1.0 it saturates. `scripts/check_temporal_graph.py` reproduces that measurement.

        Fidelity correction, 31 December 2026: the default is 1.0 here, not the 0.5 this docstring measured. The
        released implementation initialises these factors at 1.0, and matching the release is the point of this
        backbone; the measurement above is kept because it says what that choice costs at initialisation."""
        super().__init__()
        H, L, J, K = rank
        self.core = nn.Parameter(torch.empty(H, L, J, K).normal_(std=init_std))
        self.w_t = nn.Parameter(torch.empty(n_slots, H).normal_(std=init_std))
        self.w_n = nn.Parameter(torch.empty(n_nodes, L).normal_(std=init_std))
        self.w_s = nn.Parameter(torch.empty(n_steps, J).normal_(std=init_std))
        self.w_e = nn.Parameter(torch.empty(n_steps, K).normal_(std=init_std))

    def forward(self, slot):
        """slot: LongTensor (B,) -> adjacency (B, N, T, T).

        Orientation: the softmax runs over dim=-1, the target axis, so for each source slot the weights it
        distributes over the target slots sum to one: A[l, w] >= 0 and sum_w A[l, w] = 1. The convolution then
        contracts the source axis. This matches the released implementation, whose adjacency is
        (batch, node, source, target) with the softmax over the last axis; the paper's Eq. 4 does not fix which
        axis the normalisation runs over.
        """
        return torch.softmax(torch.relu(self.logits(slot)), dim=-1)

    def logits(self, slot):
        """The pre-softmax scores, (B, N, T, T). Exposed so a variant can add to them before the softmax."""
        wt = self.w_t[slot]
        return torch.einsum("hljk,bh,nl,tj,sk->bnts", self.core, wt, self.w_n, self.w_s, self.w_e)


class TemporalGraphConv(nn.Module):
    """Eq. 5: out[n, w, :] = sum_l A^n[l, w] x[n, l, :], the graph contracting the source axis l."""

    def forward(self, x, adjacency):
        """x: (B, N, T, d); adjacency: (B, N, T, T) as (source, target) -> (B, N, T, d)."""
        return torch.einsum("bnlw,bnld->bnwd", adjacency, x)
