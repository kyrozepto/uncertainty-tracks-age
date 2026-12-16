"""Optimiser and learning-rate schedule.

Two parameter groups (ch03:1234-1289): the pretrained backbone moves at
7.5e-5 while the freshly initialised heads move at 1e-3, roughly thirteen times
faster, so the heads can converge without dragging the pretrained features off
their initialisation.

The schedule is linear warmup for 250 steps then cosine decay. Those steps are
**optimiser steps, not micro-batches**: ch03 counts 250 warmup steps against 66
updates per epoch, so warmup ends partway through epoch four. Stepping the
scheduler per micro-batch would make warmup end twice as early and silently
change the schedule every ablation cell shares.
"""

from __future__ import annotations

import math

from torch import nn, optim

from ..config import TrainConfig

__all__ = ["build_optimizer", "build_scheduler", "steps_per_epoch", "total_steps"]


def build_optimizer(
    backbone_params: list[nn.Parameter],
    head_params: list[nn.Parameter],
    cfg: TrainConfig,
    backbone_layers: list[tuple[float, list[nn.Parameter]]] | None = None,
) -> optim.Optimizer:
    """Two groups, or one group per backbone depth under layer-wise decay (R1).

    ``backbone_layers`` must partition ``backbone_params`` exactly; the deepest
    group keeps the name ``backbone`` so its learning rate is logged under the
    same key as every earlier cell.
    """
    if backbone_layers is None:
        backbone_groups = [{"params": backbone_params, "lr": cfg.optim.lr_backbone, "name": "backbone"}]
    else:
        listed = [id(p) for _, params in backbone_layers for p in params]
        if sorted(listed) != sorted(id(p) for p in backbone_params) or len(set(listed)) != len(listed):
            raise ValueError("backbone_layers must partition the backbone parameters exactly")
        last = len(backbone_layers) - 1
        backbone_groups = [
            {"params": params, "lr": cfg.optim.lr_backbone * scale,
             "name": "backbone" if depth == last else f"backbone_d{depth:02d}"}
            for depth, (scale, params) in enumerate(backbone_layers)
        ]
    return optim.AdamW(
        [*backbone_groups, {"params": head_params, "lr": cfg.optim.lr_head, "name": "heads"}],
        weight_decay=cfg.optim.weight_decay,
    )


def steps_per_epoch(n_train: int, cfg: TrainConfig) -> int:
    """Optimiser updates per epoch: ceil(n / effective batch)."""
    return math.ceil(n_train / cfg.effective_batch_size)


def total_steps(n_train: int, cfg: TrainConfig) -> int:
    return steps_per_epoch(n_train, cfg) * cfg.epochs


def build_scheduler(optimizer: optim.Optimizer, cfg: TrainConfig, total: int):
    """Linear warmup then cosine decay, as a multiplier on each group's base LR."""
    warmup = cfg.optim.warmup_steps
    constant = cfg.optim.scheduler == "constant"

    def factor(step: int) -> float:
        if step < warmup:
            # Warmup spans steps 0..warmup inclusive: step 0 starts just above
            # zero (a first step at exactly zero LR would be wasted) and step
            # `warmup` is the first at the full rate, matching ch03's "250
            # warmup steps" as a count of steps taken before full speed.
            return (step + 1) / (warmup + 1)
        if constant:
            return 1.0
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)
