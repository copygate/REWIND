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

The falsifier this arm exists to answer (written before the arm, in `docs/repeat-gate-design.md`): on the cells
where the exact-match rule does NOT fire, the arm must beat the backbone it was trained with, with a paired
day-block interval excluding zero, and on the cells where the rule does fire it must not be worse than the rule.

Nothing here has a result. It has tests, in `tests/unit/test_repeat_gate.py`.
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

    def __init__(self, n_nodes: int, lag: int = DEFAULT_LAG, recent_window: int = RECENT_WINDOW, tol: float = 0.0):
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.lag = int(lag)
        self.recent_window = int(recent_window)
        self.tol = float(tol)
        self.register_buffer("node_scale", torch.ones(self.n_nodes))
        self.register_buffer("node_mean", torch.zeros(self.n_nodes))
        self.register_buffer("copy_propensity", torch.zeros(self.n_nodes))
        # (steps, N) fraction of the last `recent_window` origins whose window matched exactly, indexed by the
        # origin step itself. Fitted once on the whole array from the past only: row o is built from steps below o.
        self.register_buffer("recent_rate", torch.zeros(1, self.n_nodes))
        self.register_buffer("fitted", torch.zeros(1, dtype=torch.bool))

    # ---------------------------------------------------------------- fitting, from the train split
    @torch.no_grad()
    def fit(self, raw, sp, seq_x: int, lag: int | None = None, mean_flow: float = 0.0, std_flow: float = 1.0) -> None:
        """Fit every buffer from the training split, before the first gradient step. Never reads a target.

        `node_scale` and `node_mean` are stored in the same units the model's input is in, i.e. divided by the global
        training scalars. The input windows arrive standardised, so a deviation expressed in the sensor's own spread
        has to be divided by the sensor's spread in those same units; dividing a standardised deviation by a raw
        spread would shrink it by the global standard deviation, and a gate reading it would see almost nothing.
        """
        lag = self.lag if lag is None else int(lag)
        std_flow = float(std_flow) if float(std_flow) != 0.0 else 1.0
        raw = np.asarray(raw, dtype=np.float64)
        T, N = raw.shape
        if N != self.n_nodes:
            raise ValueError(f"the raw array has {N} sensors; this module was built for {self.n_nodes}")
        steps = np.asarray(sp["train"]["step"]) + int(seq_x)
        if steps.min() < 0 or steps.max() >= T:
            raise IndexError("training steps fall outside the array")
        train = raw[np.unique(steps)]
        self.node_scale.copy_(torch.tensor(np.clip(train.std(axis=0) / std_flow, 1e-3, None), dtype=torch.float32))
        self.node_mean.copy_(torch.tensor((train.mean(axis=0) - float(mean_flow)) / std_flow, dtype=torch.float32))

        # match[a, n]: the window starting at step a equals the window starting at a - lag. Row a is a property of
        # steps below a + seq_x, i.e. of the past relative to the origin a + seq_x, so indexing it by the origin is
        # causal. The released arrays are integer counts, so equality is exact and a tolerance is only needed for
        # float round-off after standardisation, which the tests cover with a non-zero tol.
        win = np.lib.stride_tricks.sliding_window_view(raw, int(seq_x), axis=0)      # (T - seq_x + 1, N, seq_x)
        if len(win) <= lag:
            raise ValueError(f"the array is too short for a lag of {lag}: {T} steps, {len(win)} windows")
        # match[a, n]: the window starting at a equals the window starting at a - lag. Row a is filled for a >= lag
        # and False before it, so the array is indexed by the window start itself, which is what the origin maps to.
        match = np.zeros((len(win), N), dtype=bool)
        match[lag:] = (win[lag:] == win[:-lag]).all(axis=2)
        cum = np.concatenate([np.zeros((1, N)), np.cumsum(match, axis=0)], axis=0)   # (M + 1, N)
        # recent rate at origin o = a + seq_x: matches among the `recent_window` origins up to and including o
        rate = np.zeros((T, N), dtype=np.float32)
        for o in range(T):
            a = o - int(seq_x)
            if a < 0:
                continue
            hi = min(a + 1, len(match))
            lo = max(0, hi - self.recent_window)
            if hi <= 0:
                continue
            rate[o] = (cum[hi] - cum[lo]) / float(hi - lo)
        self.recent_rate = torch.tensor(rate, dtype=torch.float32)

        origin_a = steps - int(seq_x)
        valid = origin_a >= 0
        if valid.any():
            self.copy_propensity.copy_(torch.tensor(match[origin_a[valid]].mean(axis=0), dtype=torch.float32))
        self.fitted[0] = True

    # ---------------------------------------------------------------- the features
    def forward(self, x: torch.Tensor, x_week: torch.Tensor, origins: torch.Tensor | None = None) -> torch.Tensor:
        """x, x_week: (B, T, N) standardised windows one lag apart; origins: (B,) int64 origin steps.

        Returns (B, N, F). Every feature is a function of the two windows and of buffers fitted on the train split.
        """
        if not bool(self.fitted[0]):
            raise RuntimeError("the repeat evidence is not fitted: call fit() on the train split first")
        if x.dim() != 3 or x_week.shape != x.shape:
            raise ValueError(f"expected two (B, T, N) windows; got {tuple(x.shape)} and {tuple(x_week.shape)}")
        B, T, N = x.shape
        scale = self.node_scale.to(dtype=x.dtype, device=x.device)
        dev = (x - x_week).abs()
        eq = (dev <= self.tol).to(x.dtype)
        match_frac = eq.mean(dim=1)                                   # (B, N)
        exact = (match_frac >= 1.0).to(x.dtype)
        n_match = eq.sum(dim=1)
        mean_dev = dev.mean(dim=1) / scale
        max_dev = dev.amax(dim=1) / scale
        lag_std = x_week.std(dim=1, unbiased=False) / scale
        stuck = self._stuck_share(x)
        level = (x[:, -1, :] - self.node_mean.to(dtype=x.dtype, device=x.device)) / scale
        prop = self.copy_propensity.to(dtype=x.dtype, device=x.device)[None, :].expand(B, N)
        rate = self._recent(origins, B, N, x.dtype, x.device)
        return torch.stack([exact, match_frac, n_match, mean_dev, max_dev, lag_std, rate, prop, stuck, level],
                           dim=-1)                                    # (B, N, 10)

    def _stuck_share(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N): fraction of consecutive pairs inside the window that are identical."""
        if x.shape[1] < 2:
            return torch.zeros(x.shape[0], x.shape[2], dtype=x.dtype, device=x.device)
        same = ((x[:, 1:] - x[:, :-1]).abs() <= self.tol).to(x.dtype)
        return same.mean(dim=1)

    def _recent(self, origins, B, N, dtype, device):
        """(B, N): the fitted recent match rate at each origin, zeros when no origin is supplied."""
        if origins is None:
            return torch.zeros(B, N, dtype=dtype, device=device)
        table = self.recent_rate.to(dtype=dtype, device=device)
        idx = origins.to(device=device, dtype=torch.long).clamp(0, table.shape[0] - 1)
        return table[idx]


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

    def __init__(self, n_features: int = RepeatEvidence.N_FEATURES, hidden: int = 16, horizon: int = 12,
                 use_disagreement: bool = True):
        super().__init__()
        self.horizon = int(horizon)
        self.use_disagreement = bool(use_disagreement)
        self.enc = nn.Linear(int(n_features), int(hidden))
        self.out = nn.Parameter(torch.zeros(self.horizon, int(hidden)))
        self.bias = nn.Parameter(torch.zeros(self.horizon))
        self.diss = nn.Parameter(torch.zeros(self.horizon)) if self.use_disagreement else None

    def forward(self, f: torch.Tensor, disagree: torch.Tensor) -> torch.Tensor:
        """f: (B, N, F); disagree: (B, H, N) -> blend weight (B, H, N)."""
        return self.weight(f, disagree)

    def logit(self, f: torch.Tensor, disagree: torch.Tensor) -> torch.Tensor:
        """(B, N, F), (B, H, N) -> (B, H, N) the gate's logit, before the squash."""
        e = torch.tanh(self.enc(f))                                   # (B, N, hidden)
        z = torch.einsum("bnh,fh->bnf", e, self.out).permute(0, 2, 1)  # (B, H, N)
        if self.diss is not None:
            z = z + self.diss.view(1, self.horizon, 1) * disagree
        return z + self.bias.view(1, self.horizon, 1)

    def weight(self, f: torch.Tensor, disagree: torch.Tensor) -> torch.Tensor:
        """(B, N, F), (B, H, N) -> (B, H, N) blend weight in (-1, 1), exactly 0 at initialisation."""
        return torch.tanh(self.logit(f, disagree))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ReGFormer(nn.Module):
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

    def __init__(self, base, n_slots: int = 2016, lag: int = DEFAULT_LAG, hidden: int = 16, mode: str = "arm",
                 use_disagreement: bool = True, warmup: int = 0, ramp: int = 0, tol: float = 0.0,
                 regformer_l2: float = 0.05, decision_weight: float = 1.0):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}; got {mode!r}")
        self.backbone = base
        self.mode = mode
        self.lag = int(lag)
        self.n_slots = int(n_slots)
        cfg = getattr(base, "cfg", None)
        if cfg is None:
            raise ValueError("the backbone must expose its config (DSTFGCN does)")
        self.horizon, self.n_nodes = int(cfg.horizon), int(cfg.n_nodes)
        self.evidence = RepeatEvidence(cfg.n_nodes, lag=self.lag, tol=tol)
        self.head = GateHead(hidden=hidden, horizon=self.horizon, use_disagreement=use_disagreement)
        self.warmup, self.ramp = int(warmup), int(ramp)
        self.regformer_l2 = float(regformer_l2)
        self.decision_weight = float(decision_weight)
        self._epoch = 0
        self.last = {}

    # ---------------------------------------------------------------- the schedule
    def set_epoch(self, epoch: int) -> None:
        """Called by the training loop once per epoch; drives the gate's warmup ramp."""
        self._epoch = int(epoch)

    def gate_scale(self) -> float:
        """0 while the gate is held shut, then a linear ramp to 1, then 1."""
        if self.ramp <= 0:
            return 0.0 if self._epoch < self.warmup else 1.0
        if self._epoch < self.warmup:
            return 0.0
        return float(min(1.0, (self._epoch - self.warmup + 1) / float(self.ramp)))

    # ---------------------------------------------------------------- fitting
    def prepare(self, raw, sp, mean_flow, std_flow, seq_x, slots):
        """Fit the evidence buffers on the train split and freeze them, before the first gradient step."""
        self.evidence.fit(raw, sp, seq_x, lag=self.lag, mean_flow=mean_flow, std_flow=std_flow)
        for name in ("node_scale", "node_mean", "copy_propensity", "recent_rate"):
            getattr(self.evidence, name).requires_grad_(False)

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
        y = self.backbone(x, slot=slot, adjacency=adjacency)                     # (B, H, N)
        f = self.evidence(x, x_week, origins)                                    # (B, N, F)
        if self.mode == "blind":
            f = torch.zeros_like(f)
        scale = self.evidence.node_scale.to(dtype=x.dtype, device=x.device)[None, None, :]
        disagree = (y - lagged) / scale                                          # (B, H, N), the model's own gap
        z = self.head.logit(f, disagree)                                         # (B, H, N)
        w = torch.tanh(z)
        # a missing lagged value is not a value: the gate cannot substitute it, and a zero here means missing
        missing = (lagged == 0)
        w = w.masked_fill(missing, 0.0) * self.gate_scale()
        out = y + w * (lagged - y)                                               # exactly y while the gate is shut
        self.last = {"weight": w.detach(), "logit": z, "forecast": y, "lagged": lagged, "target_mask": None,
                     "weight_mean": float(w.detach().mean()), "weight_abs_mean": float(w.detach().abs().mean()),
                     "fire_rate": float((w.detach() >= 0.5).to(w.dtype).mean()), "gate_scale": self.gate_scale(),
                     "features": f.detach()}
        return out

    # ---------------------------------------------------------------- loss, diagnostics, counts
    def loss(self, pred, target):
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
        from regformer.training import masked_huber
        from torch.nn import functional as F
        base = masked_huber(pred, target)
        z, y, v = self.last.get("logit"), self.last.get("forecast"), self.last.get("lagged")
        if z is None or y is None or v is None:
            return base
        with torch.no_grad():
            m = (target != 0) & (v != 0)
            better = ((v.detach() - target).abs() < (y.detach() - target).abs()).to(z.dtype)
        if bool(m.any()):
            decision = F.binary_cross_entropy_with_logits(z[m], better[m])
        else:
            decision = z.sum() * 0.0
        return base + self.decision_weight * decision + self.regformer_l2 * (self.last["weight"] ** 2).mean()

    def diagnostics(self):
        """The scalars a run can log. The tensors the objective needs are not diagnostics."""
        keep = ("weight_mean", "weight_abs_mean", "fire_rate", "gate_scale")
        return {k: self.last[k] for k in keep if k in self.last}

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def mechanism_parameter_count(self):
        """Everything the mechanism adds: the evidence buffers are fitted, so this is the head alone."""
        return self.head.parameter_count()
