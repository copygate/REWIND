"""The repeat gate: the week-lag repetition structure inside the trained model, not applied after it.

What it is. For every (window, horizon, sensor) cell the model predicts, the gate decides how far to move that
prediction toward the value observed one week earlier at the same phase of the week. The decision is a learned
function of two things:

  * repeat evidence read from the input window and the week-earlier window (how exactly the window repeats, how
    far it deviates, how dispersed the week-earlier values are, whether the sensor habitually repeats, whether the
    sensor is frozen); and
  * the model's own disagreement with the week-earlier value at that horizon, in units of the sensor's spread.

The second input is what a fixed rule cannot have: the gate is the network judging its own forecast against the
lagged value, cell by cell, rather than a threshold on equality. The first input is what lets it fire where the
rule cannot: a window that repeats eleven of twelve steps, or repeats closely but not exactly, is invisible to a
rule that requires all twelve to match to the bit.

Why it lives inside the model. A rule applied to a saved prediction file is post-processing: the backbone never
sees the evidence and never adapts to it. Here the gate is trained jointly with the backbone under the same loss,
so (a) the backbone's forecast is trained knowing where substitution will happen, and (b) the gate is trained
against the same objective the model is scored on. At initialisation the gate is exactly shut (weight exactly 0),
so the arm is the backbone bit for bit and every later difference is the mechanism's.

The falsifier this arm exists to answer (written before the arm, in section 2 of `docs/DESIGN.md`): on the cells
where the exact-match rule does NOT fire, the arm must beat the backbone it was trained with, with a paired
day-block interval excluding zero, and on the cells where the rule does fire it must not be worse than the rule.

Nothing here has a result. It has tests, in `tests/`.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

DEFAULT_LAG = 2016          # one week of five-minute steps
RECENT_WINDOW = 288         # one day of five-minute steps


class RepeatEvidence(nn.Module):
    """Ten per-node features describing how a window repeats one lag earlier, plus the buffers they need.

    The features, in the order they are stacked (all computed from the input window and the lagged window, which
    both end at the forecast origin, so nothing at or after the origin enters):

    0. `exact`            all window steps equal the same steps one lag earlier: the fixed rule's own trigger
    1. `match_frac`       fraction of steps that match
    2. `n_match`          how many of the steps match
    3. `mean_abs_dev`     mean |x - x_lag| in units of the sensor's own training spread: "near" repetition
    4. `max_abs_dev`      the largest such deviation
    5. `lagged_dispersion`  spread of the lagged window in the same units: how much the value moves at all
    6. `recent_rate`      fraction of the last day of origins whose window matched exactly (causal, from a buffer)
    7. `copy_propensity`  fraction of the training origins whose window matched exactly, per sensor
    8. `stuck_frac`       fraction of consecutive equal pairs inside the window: a frozen sensor
    9. `level`            the last input value in units of the sensor's spread

    `node_scale` (the per-sensor training standard deviation) is a buffer, not a feature: it is the unit every
    deviation above is expressed in, and it is what makes one gate work across sensors of different size.
    """

    FEATURES = ("exact", "match_frac", "n_match", "mean_abs_dev", "max_abs_dev", "lagged_dispersion",
                "recent_rate", "copy_propensity", "stuck_frac", "level")
    N_FEATURES = len(FEATURES)

    def __init__(self, node_count: int, lag_steps: int = DEFAULT_LAG, recent_window_steps: int = RECENT_WINDOW, match_tolerance: float = 0.0):
        super().__init__()
        self.node_count = int(node_count)
        self.lag_steps = int(lag_steps)
        self.recent_window_steps = int(recent_window_steps)
        self.match_tolerance = float(match_tolerance)
        self.register_buffer("node_scale", torch.ones(self.node_count))
        self.register_buffer("node_mean", torch.zeros(self.node_count))
        self.register_buffer("copy_propensity", torch.zeros(self.node_count))
        # (steps, N) fraction of the last `recent_window` origins whose window matched exactly, indexed by the
        # origin step itself. Fitted once on the whole array from the past only: row o is built from steps below o.
        self.register_buffer("recent_match_rate", torch.zeros(1, self.node_count))
        self.register_buffer("buffers_fitted", torch.zeros(1, dtype=torch.bool))

    # ---------------------------------------------------------------- fitting, from the train split
    @torch.no_grad()
    def fit(self, raw, splits, input_length: int, lag_steps: int | None = None, flow_mean: float = 0.0, flow_std: float = 1.0) -> None:
        """Fit every buffer from the training split, before the first gradient step. Never reads a target.

        `node_scale` and `node_mean` are stored in the same units the model's input is in, i.e. divided by the global
        training scalars. The input windows arrive standardised, so a deviation expressed in the sensor's own spread
        has to be divided by the sensor's spread in those same units; dividing a standardised deviation by a raw
        spread would shrink it by the global standard deviation, and a gate reading it would see almost nothing.
        """
        lag_steps = self.lag_steps if lag_steps is None else int(lag_steps)
        flow_std = float(flow_std) if float(flow_std) != 0.0 else 1.0
        raw = np.asarray(raw, dtype=np.float64)
        T, N = raw.shape
        if N != self.node_count:
            raise ValueError(f"the raw array has {N} sensors; this module was built for {self.node_count}")
        origin_steps = np.asarray(splits["train"]["step"]) + int(input_length)
        if origin_steps.min() < 0 or origin_steps.max() >= T:
            raise IndexError("training steps fall outside the array")
        training_rows = raw[np.unique(origin_steps)]
        self.node_scale.copy_(torch.tensor(np.clip(training_rows.std(axis=0) / flow_std, 1e-3, None), dtype=torch.float32))
        self.node_mean.copy_(torch.tensor((training_rows.mean(axis=0) - float(flow_mean)) / flow_std, dtype=torch.float32))

        # match[a, n]: the window starting at step a equals the window starting at a - lag. Row a is a property of
        # steps below a + seq_x, i.e. of the past relative to the origin a + seq_x, so indexing it by the origin is
        # causal. The released arrays are integer counts, so equality is exact and a tolerance is only needed for
        # float round-off after standardisation, which the tests cover with a non-zero tol.
        windows = np.lib.stride_tricks.sliding_window_view(raw, int(input_length), axis=0)      # (T - seq_x + 1, N, seq_x)
        if len(windows) <= lag_steps:
            raise ValueError(f"the array is too short for a lag of {lag_steps}: {T} steps, {len(windows)} windows")
        # match[a, n]: the window starting at a equals the window starting at a - lag. Row a is filled for a >= lag
        # and False before it, so the array is indexed by the window start itself, which is what the origin maps to.
        matches = np.zeros((len(windows), N), dtype=bool)
        matches[lag_steps:] = (windows[lag_steps:] == windows[:-lag_steps]).all(axis=2)
        cumulative_matches = np.concatenate([np.zeros((1, N)), np.cumsum(matches, axis=0)], axis=0)   # (M + 1, N)
        # recent rate at origin o = a + seq_x: matches among the `recent_window` origins up to and including o
        recent_match_table = np.zeros((T, N), dtype=np.float32)
        for origin in range(T):
            window_start = origin - int(input_length)
            if window_start < 0:
                continue
            upper_index = min(window_start + 1, len(matches))
            lower_index = max(0, upper_index - self.recent_window_steps)
            if upper_index <= 0:
                continue
            recent_match_table[origin] = (cumulative_matches[upper_index] - cumulative_matches[lower_index]) / float(upper_index - lower_index)
        self.recent_match_rate = torch.tensor(recent_match_table, dtype=torch.float32)

        window_starts = origin_steps - int(input_length)
        has_start = window_starts >= 0
        if has_start.any():
            self.copy_propensity.copy_(torch.tensor(matches[window_starts[has_start]].mean(axis=0), dtype=torch.float32))
        self.buffers_fitted[0] = True

    # ---------------------------------------------------------------- the features
    def forward(self, x: torch.Tensor, x_week: torch.Tensor, origins: torch.Tensor | None = None) -> torch.Tensor:
        """x, x_week: (B, T, N) standardised windows one lag apart; origins: (B,) int64 origin steps.

        Returns (B, N, F). Every feature is a function of the two windows and of buffers fitted on the train split.
        """
        if not bool(self.buffers_fitted[0]):
            raise RuntimeError("the repeat evidence is not fitted: call fit() on the train split first")
        if x.dim() != 3 or x_week.shape != x.shape:
            raise ValueError(f"expected two (B, T, N) windows; got {tuple(x.shape)} and {tuple(x_week.shape)}")
        B, T, N = x.shape
        node_scale_values = self.node_scale.to(dtype=x.dtype, device=x.device)
        absolute_deviation = (x - x_week).abs()
        step_matches = (absolute_deviation <= self.match_tolerance).to(x.dtype)
        match_fraction = step_matches.mean(dim=1)                                   # (B, N)
        exact_match = (match_fraction >= 1.0).to(x.dtype)
        matching_step_count = step_matches.sum(dim=1)
        mean_deviation = absolute_deviation.mean(dim=1) / node_scale_values
        max_deviation = absolute_deviation.amax(dim=1) / node_scale_values
        lagged_dispersion = x_week.std(dim=1, unbiased=False) / node_scale_values
        stuck_fraction = self._stuck_fraction(x)
        level = (x[:, -1, :] - self.node_mean.to(dtype=x.dtype, device=x.device)) / node_scale_values
        copy_propensity_values = self.copy_propensity.to(dtype=x.dtype, device=x.device)[None, :].expand(B, N)
        recent_match_rates = self._recent_match_rates(origins, B, N, x.dtype, x.device)
        return torch.stack([exact_match, match_fraction, matching_step_count, mean_deviation, max_deviation, lagged_dispersion, recent_match_rates, copy_propensity_values, stuck_fraction, level],
                           dim=-1)                                    # (B, N, 10)

    def _stuck_fraction(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N): fraction of consecutive pairs inside the window that are identical."""
        if x.shape[1] < 2:
            return torch.zeros(x.shape[0], x.shape[2], dtype=x.dtype, device=x.device)
        identical_pairs = ((x[:, 1:] - x[:, :-1]).abs() <= self.match_tolerance).to(x.dtype)
        return identical_pairs.mean(dim=1)

    def _recent_match_rates(self, origins, B, N, dtype, device):
        """(B, N): the fitted recent match rate at each origin, zeros when no origin is supplied."""
        if origins is None:
            return torch.zeros(B, N, dtype=dtype, device=device)
        recent_match_table = self.recent_match_rate.to(dtype=dtype, device=device)
        origin_indices = origins.to(device=device, dtype=torch.long).clamp(0, recent_match_table.shape[0] - 1)
        return recent_match_table[origin_indices]


class GateHead(nn.Module):
    """Repeat evidence plus the model's own disagreement -> a per-horizon blend weight in (-1, 1).

    One shared tanh encoder over the ten features, then twelve readouts, one per horizon. Each readout adds its own
    coefficient on the model's disagreement with the lagged value, so a horizon can learn "trust the week-earlier
    value here" independently of another. The readout weights start at zero, so the gate starts exactly shut:
    tanh(0) = 0 and the arm returns the backbone's forecast bit for bit.

    The weight is bounded by tanh rather than clamped to [0, 1]: a negative weight means the gate has learned to
    move AWAY from the week-earlier value, which is a real case (a repetition that misleads) and one the fixed rule
    cannot express.
    """

    def __init__(self, feature_count: int = RepeatEvidence.N_FEATURES, hidden_width: int = 16, forecast_horizon: int = 12,
                 uses_disagreement: bool = True):
        super().__init__()
        self.forecast_horizon = int(forecast_horizon)
        self.use_disagreement = bool(uses_disagreement)
        self.encoder = nn.Linear(int(feature_count), int(hidden_width))
        self.readout_weights = nn.Parameter(torch.zeros(self.forecast_horizon, int(hidden_width)))
        self.readout_bias = nn.Parameter(torch.zeros(self.forecast_horizon))
        self.disagreement_coefficients = nn.Parameter(torch.zeros(self.forecast_horizon)) if self.use_disagreement else None

    def forward(self, features: torch.Tensor, disagreement: torch.Tensor) -> torch.Tensor:
        """f: (B, N, F); disagree: (B, H, N) -> blend weight (B, H, N)."""
        return self.blend_weight(features, disagreement)

    def logit(self, features: torch.Tensor, disagreement: torch.Tensor) -> torch.Tensor:
        """(B, N, F), (B, H, N) -> (B, H, N) the gate's logit, before the squash."""
        encoded = torch.tanh(self.encoder(features))                                   # (B, N, hidden)
        gate_logit = torch.einsum("bnh,fh->bnf", encoded, self.readout_weights).permute(0, 2, 1)  # (B, H, N)
        if self.disagreement_coefficients is not None:
            gate_logit = gate_logit + self.disagreement_coefficients.view(1, self.forecast_horizon, 1) * disagreement
        return gate_logit + self.readout_bias.view(1, self.forecast_horizon, 1)

    def blend_weight(self, features: torch.Tensor, disagreement: torch.Tensor) -> torch.Tensor:
        """(B, N, F), (B, H, N) -> (B, H, N) blend weight in (-1, 1), exactly 0 at initialisation."""
        return torch.tanh(self.logit(features, disagreement))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class REWIND(nn.Module):
    """The backbone, untouched, plus the repeat gate at its output. Trained end to end by the same loop.

    Modes:
      * `arm`    the mechanism: evidence as computed;
      * `blind`  the same modules with the evidence replaced by zeros, so the gate still has its disagreement term,
                 the same capacity and the same compute, and no repeat evidence at all. A gain that survives this
                 control is not the repeat structure.

    The loop builds `x_week` and the lagged target values for this arm because it declares `wants_week` and
    `wants_lagged`. `set_epoch` drives the warmup: the gate is multiplied by a ramp that is 0 for the first
    `warmup` epochs and reaches 1 `ramp` epochs later, so the backbone establishes itself before the gate is allowed
    to move predictions. Without it, an untrained backbone is worse than persistence nearly everywhere, the gate
    opens wide in the first epochs, and the backbone's own gradient is scaled by (1 - weight) and stalls.
    """

    MODES = ("arm", "blind")
    wants_week = True
    wants_lagged = True
    wants_origins = True

    def __init__(self, backbone, slot_count: int = 2016, lag_steps: int = DEFAULT_LAG, hidden_width: int = 16, mode: str = "arm",
                 uses_disagreement: bool = True, warmup_epochs: int = 0, ramp_epochs: int = 0, match_tolerance: float = 0.0,
                 ridge_weight: float = 0.05, decision_loss_weight: float = 1.0):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}; got {mode!r}")
        self.backbone = backbone
        self.mode = mode
        self.lag_steps = int(lag_steps)
        self.n_slots = int(slot_count)
        config = getattr(backbone, "config", None)
        if config is None:
            raise ValueError("the backbone must expose its config (DSTFGCN does)")
        self.forecast_horizon, self.node_count = int(config.forecast_horizon), int(config.node_count)
        # the causality argument, as a precondition: the lagged value at horizon h is raw[origin + h - lag], which is
        # at or past the origin as soon as h >= lag. Every h <= forecast_horizon has to stay below the origin.
        if self.forecast_horizon > self.lag_steps:
            raise ValueError(f"a lag of {self.lag_steps} steps cannot serve a horizon of {self.forecast_horizon}: "
                             f"the last lagged value would sit at origin + {self.forecast_horizon - self.lag_steps}")
        self.repeat_evidence = RepeatEvidence(config.node_count, lag_steps=self.lag_steps, match_tolerance=match_tolerance)
        self.gate_head = GateHead(hidden_width=hidden_width, forecast_horizon=self.forecast_horizon, uses_disagreement=uses_disagreement)
        self.warmup_epochs, self.ramp_epochs = int(warmup_epochs), int(ramp_epochs)
        self.ridge_weight = float(ridge_weight)
        self.decision_loss_weight = float(decision_loss_weight)
        self.current_epoch = 0
        self.last_diagnostics = {}

    # ---------------------------------------------------------------- the schedule
    def set_epoch(self, epoch_number: int) -> None:
        """Called by the training loop once per epoch; drives the gate's warmup ramp."""
        self.current_epoch = int(epoch_number)

    def gate_scale(self) -> float:
        """0 while the gate is held shut, then a linear ramp to 1, then 1."""
        if self.ramp_epochs <= 0:
            return 0.0 if self.current_epoch < self.warmup_epochs else 1.0
        if self.current_epoch < self.warmup_epochs:
            return 0.0
        return float(min(1.0, (self.current_epoch - self.warmup_epochs + 1) / float(self.ramp_epochs)))

    # ---------------------------------------------------------------- fitting
    def prepare(self, raw, splits, flow_mean, flow_std, input_length, slot_count):
        """Fit the evidence buffers on the train split and freeze them, before the first gradient step."""
        self.repeat_evidence.fit(raw, splits, input_length, lag_steps=self.lag_steps, flow_mean=flow_mean, flow_std=flow_std)
        for name in ("node_scale", "node_mean", "copy_propensity", "recent_match_rate"):
            getattr(self.repeat_evidence, name).requires_grad_(False)

    # ---------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor, slot: torch.Tensor, adjacency: torch.Tensor,
                x_week: torch.Tensor | None = None, lagged: torch.Tensor | None = None,
                origins: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, T, N); lagged: (B, H, N) the values one lag before each target step -> (B, H, N).

        The backbone is called exactly as the released model is, so the arm's forecast is the released forecast
        before the gate opens.
        """
        if x_week is None or lagged is None:
            raise ValueError("the repeat gate needs the week-earlier window and the lagged target values")
        backbone_forecast = self.backbone(x, slot=slot, adjacency=adjacency)                     # (B, H, N)
        features = self.repeat_evidence(x, x_week, origins)                                    # (B, N, F)
        if self.mode == "blind":
            features = torch.zeros_like(features)
        node_scale_values = self.repeat_evidence.node_scale.to(dtype=x.dtype, device=x.device)[None, None, :]
        disagreement = (backbone_forecast - lagged) / node_scale_values                                          # (B, H, N), the model's own gap
        gate_logit = self.gate_head.logit(features, disagreement)                                         # (B, H, N)
        blend_weight = torch.tanh(gate_logit)
        # a missing lagged value is not a value: the gate cannot substitute it, and a zero here means missing
        missing_lagged = (lagged == 0)
        # the weight before the schedule: what the gate itself has learned. During the warmup the blend weight is zero
        # by construction, so only this one can tell "the gate is still shut" from "the schedule is holding it shut"
        unscaled_weight = blend_weight.masked_fill(missing_lagged, 0.0)
        blend_weight = unscaled_weight * self.gate_scale()
        blended_forecast = backbone_forecast + blend_weight * (lagged - backbone_forecast)                                               # exactly y while the gate is shut
        self._live_weight = blend_weight
        self.last_diagnostics = {"weight": blend_weight.detach(), "weight_unscaled": unscaled_weight.detach(),
                     "logit": gate_logit, "forecast": backbone_forecast, "lagged": lagged, "target_mask": None,
                     "weight_mean": float(blend_weight.detach().mean()), "weight_abs_mean": float(blend_weight.detach().abs().mean()),
                     "fire_rate": float((blend_weight.detach() >= 0.5).to(blend_weight.dtype).mean()), "gate_scale": self.gate_scale(),
                     "weight_unscaled_abs_mean": float(unscaled_weight.detach().abs().mean()),
                     "features": features.detach()}
        return blended_forecast

    # ---------------------------------------------------------------- loss, diagnostics, counts
    def loss(self, predictions, targets):
        """The loop's Huber on the arm's output, plus the gate's own decision objective, plus a ridge on the gate.

        Why the decision objective exists. Training the gate only through the blend makes its gradient vanish exactly
        where it matters: once the gate is saturated (tanh at 1) the blend stops responding, the backbone's own
        gradient is scaled by (1 - weight) and stalls, and nothing pulls either back. Measured on synthetic data: the
        gate saturated at 1 on every cell within a few epochs. So the gate also carries a direct, well-conditioned
        objective on the decision it is making, at the same cells and from the same targets the model already trains
        on: for each cell, will the week-earlier value be closer to the truth than the backbone's own forecast? That
        is the label; the gate's logit is trained against it. The label moves with the backbone as it learns, so the
        two remain coupled, and the blend still trains the backbone.

        The ridge makes opening cost something, so a gate that fires everywhere is only cheap if it is right.
        """
        from utils.util import masked_huber
        from torch.nn import functional as F
        backbone_loss = masked_huber(predictions, targets)
        gate_logit, forecast, lagged_values = self.last_diagnostics.get("logit"), self.last_diagnostics.get("forecast"), self.last_diagnostics.get("lagged")
        if gate_logit is None or forecast is None or lagged_values is None:
            return backbone_loss
        with torch.no_grad():
            scored_cells = (targets != 0) & (lagged_values != 0)
            lagged_is_closer = ((lagged_values.detach() - targets).abs() < (forecast.detach() - targets).abs()).to(gate_logit.dtype)
        if bool(scored_cells.any()):
            decision_loss = F.binary_cross_entropy_with_logits(gate_logit[scored_cells], lagged_is_closer[scored_cells])
        else:
            decision_loss = gate_logit.sum() * 0.0
        # the ridge has to be taken on the live weight: the diagnostics copy is detached, and a detached mean(w^2)
        # is a constant that changes the printed loss and nothing else
        live_weight = getattr(self, "_live_weight", None)
        ridge = 0.0 if live_weight is None else self.ridge_weight * (live_weight ** 2).mean()
        return backbone_loss + self.decision_loss_weight * decision_loss + ridge

    def diagnostics(self):
        """The scalars a run can log. The tensors the objective needs are not diagnostics."""
        keep = ("weight_mean", "weight_abs_mean", "fire_rate", "gate_scale", "weight_unscaled_abs_mean")
        return {k: self.last_diagnostics[k] for k in keep if k in self.last_diagnostics}

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def mechanism_parameter_count(self):
        """Everything the mechanism adds: the evidence buffers are fitted, so this is the head alone."""
        return self.gate_head.parameter_count()
