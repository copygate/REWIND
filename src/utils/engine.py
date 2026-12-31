"""The trainer: one model, its optimiser, and the two steps a run consists of.

`trainer.train` is one batch of training and `trainer.eval` one batch of scoring; the epoch loop, the checkpoint rule
and the final test pass live in `src/main.py`, which is where the published repository puts them too. The reason the split
is the same is not imitation: it is that the loop is the part a reader has to check for leakage, and it should be in
one screen of one file.
"""
import torch
import torch.optim as optim

from utils import util
from module.DSTFGCN import DSTFGCN, BackboneConfig
from module.REWIND import REWIND

ARMS = ("base", "rewind", "rewind_blind", "rewind_sim")


def build_model(config, arm):
    """The backbone, and REWIND over it. One place, so the arm a run trained is the arm a report rebuilds."""
    backbone = DSTFGCN(BackboneConfig(node_count=config["num_nodes"], input_length=config["input_length"],
                                  forecast_horizon=config["output_dim"], feature_width=config["hidden_dimension"],
                                  layer_count=config["layers"], slot_count=config["N_t"], input_channels=config["input_dim"],
                                  diffusion_orders=config.get("diffusion_orders", 1),
                                  dropout=config.get("drop", 0.2)))
    if arm == "base":
        return backbone
    if arm in ("rewind", "rewind_blind", "rewind_sim"):
        #   rewind        the mechanism: the evidence, and the model's own disagreement with the lagged value
        #   rewind_blind  the capacity-matched control: the same head, the evidence replaced by zeros
        #   rewind_sim    the ablation: the evidence without the disagreement term
        return REWIND(backbone, slot_count=config["N_t"], lag_steps=config.get("lag", config["N_t"]),
                         hidden_width=config.get("rewind_hidden", 16),
                         mode={"rewind": "arm", "rewind_blind": "blind", "rewind_sim": "arm"}[arm],
                         uses_disagreement=(arm != "rewind_sim"),
                         warmup_epochs=config.get("rewind_warmup", 0), ramp_epochs=config.get("rewind_ramp", 0),
                         ridge_weight=config.get("rewind_l2", 0.05),
                         decision_loss_weight=config.get("rewind_decision_weight", 1.0))
    raise SystemExit(f"unknown arm {arm}; choose from {', '.join(ARMS)}")


class Trainer:
    """A model, its optimiser and its schedule, with the two steps the loop calls."""

    def __init__(self, config, adjacency, device="cpu", arm="rewind", model=None):
        self.config = config
        self.device = torch.device(device)
        self.model = (build_model(config, arm) if model is None else model).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=config["learning_rate"],
                                    weight_decay=config["weight_decay"])
        self.scheduler = optim.lr_scheduler.MultiStepLR(self.optimizer,
                                                        milestones=config.get("lr_decay_milestones", []),
                                                        gamma=config.get("learning_rate_decay", 1.0))
        self.gradient_clip = float(config.get("grad_clip", 5.0))
        self.adjacency = torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)

    def train(self, x, y, slot, **extra):
        """One batch. Returns (loss, mae, rmse) in raw flow units."""
        self.model.train()
        self.optimizer.zero_grad()
        pred = self.model(x, slot=slot, adjacency=self.adjacency, **extra)
        # an arm may bring its own objective; every arm that does not keeps the Huber the baseline is trained with
        loss = self.model.loss(pred, y) if hasattr(self.model, "loss") else util.masked_huber(pred, y)
        if not (torch.isfinite(pred).all() and torch.isfinite(loss)):
            raise FloatingPointError("non-finite prediction or loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
        if not torch.isfinite(norm):
            raise FloatingPointError("non-finite gradient norm")
        self.optimizer.step()
        with torch.no_grad():
            return (float(loss.detach()), util.masked_mae(pred.detach().cpu().numpy(), y.cpu().numpy()),
                    util.masked_rmse(pred.detach().cpu().numpy(), y.cpu().numpy()))

    @torch.no_grad()
    def eval(self, x, y, slot, **extra):
        self.model.eval()
        pred = self.model(x, slot=slot, adjacency=self.adjacency, **extra)
        loss = self.model.loss(pred, y) if hasattr(self.model, "loss") else util.masked_huber(pred, y)
        return (float(loss.detach()), util.masked_mae(pred.cpu().numpy(), y.cpu().numpy()),
                util.masked_rmse(pred.cpu().numpy(), y.cpu().numpy()))
