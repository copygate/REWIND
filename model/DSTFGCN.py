"""The full architecture: our implementation of Section 4 of Pan et al., Neural Networks 201 (2026) 108989.

Structure, following Fig. 2 and Section 4.1:

  input projection to d channels
  L layers, each holding an independent block and a sharing block; the sharing block's parameters are the same
  in every layer. Each block is a Temporal Learning Block (Section 4.2: a causal TCN and that layer's own
  per-timestamp temporal graph convolution), a Spatial Learning Block (Section 4.3: diffusion over the physical
  topology, then the input-dependent dynamic graph) and a Linear Transformation Block (Section 4.4) applied to
  the block's input. The block's three outputs are spliced to 3d and fused back to d, batch-normalised, and
  added to the layer input as a residual.
  The L layer outputs are spliced to L*d, convolved twice, and projected to the forecast horizon, which is the
  skip-connection head of Fig. 2.

Where the paper is silent, this docstring says so at the point of silence and the choice matches the released
configuration rather than inventing one.
"""
from dataclasses import dataclass

import torch
from torch import nn

from .spatial_block import DiffusionGraphConv, DynamicGraphConv
from .temporal_block import TemporalConv, TemporalGraph, TemporalGraphConv
from .linear_block import LinearBlock


@dataclass
class BackboneConfig:
    node_count: int
    input_length: int = 12
    forecast_horizon: int = 12
    # The paper's input is the flow channel alone. Extra channels are how the lag experiments enter the same
    # backbone: a day-lag window and a week-lag window are concatenated on the input axis rather than fused
    # anywhere inside, so the only parameters the change costs are the input projection's extra rows.
    input_channels: int = 1
    feature_width: int = 48
    layer_count: int = 6
    # Section 4.2.2: "Nt is a hyperparameter and is typically set to 288 (one day) or 2016 (one week)".
    # The paper does not fix one for PeMS08; the released configuration uses a week and so does this default.
    slot_count: int = 2016
    # The paper does not give the Tucker rank. The released configuration sets temporal_dim [10, 10, 4, 4],
    # i.e. H=10, L=10, J=4, K=4, so that is what this default matches.
    tucker_rank: tuple = (10, 10, 4, 4)
    # Eq. 6 sums over k = 0..K diffusion orders. The released implementation builds a single step
    # (K = 1); this default was 2, which made every arm built from the default a two-hop model that is not
    # the architecture the paper reports. Fixed here and pinned by a test.
    diffusion_orders: int = 1
    embedding_width: int = 10
    kernel_size: int = 2              # the released implementation uses kernel 2; the paper does not fix it
    dropout: float = 0.2
    # Which tensor the dynamic graph generator reads. "diffused" is the released operator, which builds U and the
    # pooling on the diffusion output; "input" is the paper's Eq. 7 and Fig. 2, which read U from the block input
    # and pool S from the diffusion. Every number before 28 December used "diffused"; the default stays there so no
    # existing run silently changes meaning, and a run that wants the paper's operator names it.
    generator_input_source: str = "diffused"


class DSTFBlock(nn.Module):
    """One block: temporal, spatial, linear, spliced and fused. Eq. 5, 6, 10, 11; Sections 4.2-4.4."""

    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.temporal_conv = TemporalConv(config.feature_width, kernel_size=config.kernel_size)
        self.temporal_graph = TemporalGraph(config.node_count, config.input_length, slot_count=config.slot_count, tucker_rank=config.tucker_rank)
        self.temporal_graph_conv = TemporalGraphConv()
        self.diffusion_conv = DiffusionGraphConv(diffusion_orders=config.diffusion_orders)
        self.dynamic_graph_conv = DynamicGraphConv(config.feature_width, embedding_width=config.embedding_width,
                                       generator_input_source=config.generator_input_source)
        self.linear_block = LinearBlock(config.feature_width)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, slot, adjacency, trust=None):
        """x: (B, N, T, d); slot: (B,); adjacency: (N, N); trust: (B, N) or None -> (B, N, T, d).

        `trust` is the per-sample, per-node confidence the provenance arm threads through both graphs. None is the
        released path, unchanged.
        """
        B, N, T, d = x.shape
        # Fig. 2 puts the three branches in parallel off the layer input: the conv pair plus temporal graph, the
        # diffusion, and the dynamic graph all read x. They are not chained through the TCN output. The dynamic
        # graph then builds its embedding and its pooling from the diffused tensor, as the released spatial block
        # does: dif_cov first, then the graph generator on dif_cov's output.
        hidden_state = self.temporal_conv(x.reshape(B * N, T, d).transpose(1, 2)).transpose(1, 2).reshape(B, N, T, d)
        temporal_output = self.temporal_graph_conv(hidden_state, self.temporal_graph(slot))           # Eq. 5, this block's own graph
        diffusion_output = self.diffusion_conv(x, adjacency, trust=trust)                  # Eq. 6, on the layer input
        spatial_output = self.dynamic_graph_conv(x, diffusion_output, trust=trust)                        # Eqs. 7-10, on the layer input
        linear_output = self.linear_block(x)                                             # Eq. 11, on the block's input
        # The block returns its three branches spliced to 3d and does not fuse them: the released model fuses
        # the shared block's 3d and the independent block's 3d together, 288 -> 48, once per layer.
        # Fidelity correction, 31 December 2026: dropout on the temporal branch as well, which the release does.
        return torch.cat([self.dropout(temporal_output), self.dropout(spatial_output), linear_output], dim=-1)         # (B, N, T, 3d)


class DSTFGCN(nn.Module):
    """The forecaster backbone.

    forward(x, slot, adjacency) with x (B, T, N) -> (B, H, N). `slot` is the periodic time slot of each window
    (the paper's phi(t)) and `adjacency` the road topology (N, N); both are required. The model does no scaling
    of its own: it takes and returns whatever units it is given, and z-scoring is the harness's job (the paper
    normalises by z-score in Section 5.1, before the model).
    """

    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(config.input_channels, config.feature_width)
        self.independent_blocks = nn.ModuleList(DSTFBlock(config) for _ in range(config.layer_count))
        self.shared_block = DSTFBlock(config)                     # one instance, reused in every layer (Section 4.5)
        # One fusion and one normalisation per layer: the layer splices six d-wide tensors (three branches from
        # each of the two blocks) and fuses 6d -> d. The released model carries a per-layer 1x1 residual
        # convolution as well; it is never applied in the released forward pass, but it is part of that model's
        # parameter count, so it is here, unused, and marked as such rather than quietly dropped.
        self.fusion_layers = nn.ModuleList(nn.Conv1d(6 * config.feature_width, config.feature_width, kernel_size=1)
                                         for _ in range(config.layer_count))
        # `residual_convs` is registered because the released model registers it: one Conv2d(hid, hid, (1, 1)) per layer
        # (model/DSTFGCN.py:25,37-39), never referenced by the forward pass at 64-88, whose residual is the identity at
        # line 74. It contributes no output and no gradient. It is here so this model's parameter count is the release's:
        # 486,286 at 170 nodes against 472,174 without it, layers * channels * (channels + 1) = 14,112 at 48 and 6.
        # Deleted on 31 December 2026 and restored the same day by decision: a reproduction whose count is short by
        # 14,112 is not the released model, and "their count includes tensors that do no work" is a claim for the paper,
        # not a number to ship in the artefact. Nothing in the forward pass changes, and tests/test_arm_contract.py
        # hooks these modules and asserts a forward pass never calls them.
        self.unused_residual_convs = nn.ModuleList(nn.Conv2d(config.feature_width, config.feature_width, kernel_size=(1, 1))
                                            for _ in range(config.layer_count))
        self.layer_normalisations = nn.ModuleList(nn.BatchNorm1d(config.feature_width) for _ in range(config.layer_count))
        # Fig. 2: a skip connection from every layer, then two convolutions, then the output projection, which
        # flattens all T steps into T*d channels and maps them to the horizon.
        # The released implementation widens every layer's skip to horizon*channels before summing, then maps
        # that back to d, then flattens T*d steps into the output projection. Ours did d -> d per layer and two
        # d -> d convolutions, which carries about a twelfth of the skip capacity. The paper's Fig. 2 draws a
        # skip connection and two convolutions without giving their widths.
        # skip_channels is hidden*8 in the released engine (384 at 48 channels), not horizon*channels; 576 is
        # the flattened channels-by-steps tensor that feeds the output projection, one stage later.
        self.skip_projection_width = 8 * config.feature_width
        self.skip_projections = nn.ModuleList(nn.Conv1d(config.feature_width, self.skip_projection_width, kernel_size=1)
                                       for _ in range(config.layer_count))
        self.head_convolution = nn.Conv1d(self.skip_projection_width, config.feature_width, kernel_size=1)
        self.output_projection = nn.Linear(config.input_length * config.feature_width, config.forecast_horizon)

    def forward(self, x, slot, adjacency, trust=None):
        """x: (B, T, N) for one input channel, or (B, T, N, C); trust: (B, N) or None. Returns (B, H, N)."""
        if adjacency is None:
            raise ValueError("DSTFGCN needs the road topology; pass adjacency=(N, N)")
        if x.dim() == 3:
            if self.config.input_channels != 1:
                raise ValueError(f"this model expects {self.config.input_channels} input channels; got a 3d tensor")
            x = x.unsqueeze(-1)
        B, T, N, C = x.shape
        if C != self.config.input_channels:
            raise ValueError(f"expected {self.config.input_channels} input channels, got {C}")
        width = self.config.feature_width
        hidden_state = self.input_projection(x.transpose(1, 2))                             # (B, N, T, d)
        layer_outputs = []
        for layer_index, block in enumerate(self.independent_blocks):
            independent_output = block(hidden_state, slot, adjacency, trust=trust)                 # (B, N, T, 3d)
            shared_output = self.shared_block(hidden_state, slot, adjacency, trust=trust)           # same parameters in every layer
            spliced = torch.cat([shared_output, independent_output], dim=-1).reshape(B * N, T, 6 * width).transpose(1, 2)
            fused_output = self.fusion_layers[layer_index](torch.relu(spliced)).transpose(1, 2).reshape(B, N, T, width)
            hidden_state = self.layer_normalisations[layer_index]((hidden_state + fused_output).reshape(B * N, T, width).transpose(1, 2))
            hidden_state = hidden_state.transpose(1, 2).reshape(B, N, T, width)
            layer_outputs.append(hidden_state)
        combined_skip = None
        for layer_output, projection in zip(layer_outputs, self.skip_projections):
            skip = projection(layer_output.reshape(B * N, T, width).transpose(1, 2))
            combined_skip = skip if combined_skip is None else combined_skip + skip
        conv_output = torch.relu(self.head_convolution(torch.relu(combined_skip)))            # (B*N, d, T)
        flattened = conv_output.transpose(1, 2).reshape(B * N, T * width)                   # all T steps, T*d channels
        return self.output_projection(flattened).reshape(B, N, self.config.forecast_horizon).permute(0, 2, 1)   # (B, H, N)

    def features(self, x, slot, adjacency, trust=None):
        """The per-position features the head reads: (B, N, T, d), one vector per sensor and past position.

        `forward` is this, then the head. Exposed so an arm that replaces the head with its own read can use the same
        trunk and the same per-position features without touching the released path.
        """
        if adjacency is None:
            raise ValueError("DSTFGCN needs the road topology; pass adjacency=(N, N)")
        if x.dim() == 3:
            x = x.unsqueeze(-1)
        B, T, N, C = x.shape
        width = self.config.feature_width
        hidden_state = self.input_projection(x.transpose(1, 2))                             # (B, N, T, d)
        layer_outputs = []
        for layer_index, block in enumerate(self.independent_blocks):
            independent_output = block(hidden_state, slot, adjacency, trust=trust)
            shared_output = self.shared_block(hidden_state, slot, adjacency, trust=trust)
            spliced = torch.cat([shared_output, independent_output], dim=-1).reshape(B * N, T, 6 * width).transpose(1, 2)
            fused_output = self.fusion_layers[layer_index](torch.relu(spliced)).transpose(1, 2).reshape(B, N, T, width)
            hidden_state = self.layer_normalisations[layer_index]((hidden_state + fused_output).reshape(B * N, T, width).transpose(1, 2))
            hidden_state = hidden_state.transpose(1, 2).reshape(B, N, T, width)
            layer_outputs.append(hidden_state)
        combined_skip = None
        for layer_output, projection in zip(layer_outputs, self.skip_projections):
            skip = projection(layer_output.reshape(B * N, T, width).transpose(1, 2))
            combined_skip = skip if combined_skip is None else combined_skip + skip
        conv_output = torch.relu(self.head_convolution(torch.relu(combined_skip)))            # (B*N, d, T)
        return conv_output.transpose(1, 2).reshape(B, N, T, width)                     # (B, N, T, d)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())
