"""Configure optimizers and learning rate schedules for reported runs."""

from argparse import Namespace

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    PolynomialLR,
    SequentialLR,
)


def build_optimizer(model: nn.Module, args: Namespace) -> Optimizer:
    """Build Adam or AdamW with optional SegFormer parameter groups."""
    params = model.parameters()
    if args.encoder_lr is not None or args.decoder_lr is not None:
        if args.encoder_lr is None or args.decoder_lr is None:
            raise ValueError("Specify both encoder and decoder learning rates")
        if min(args.encoder_lr, args.decoder_lr) <= 0:
            raise ValueError("Learning rates must be positive")
        if not hasattr(model, "get_param_groups"):
            raise ValueError("Separate learning rates require a model with parameter groups")
        params = model.get_param_groups(encoder_lr=args.encoder_lr, decoder_lr=args.decoder_lr)
    optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[args.optimizer]
    return optimizer(
        params,
        lr=args.learning_rate,
        betas=tuple(args.adam_betas),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )


def build_scheduler(optimizer: Optimizer, args: Namespace) -> LRScheduler | None:
    """Build the configured schedule, with optional linear warmup."""
    warmup = args.warmup_epochs
    if not 0 <= warmup < args.epochs:
        raise ValueError("Warmup must be nonnegative and shorter than the run")
    if args.scheduler == "none":
        if warmup:
            raise ValueError("Warmup requires a scheduler")
        return None
    remaining = args.epochs - warmup
    if args.scheduler == "cosine":
        schedule = CosineAnnealingLR(optimizer, T_max=remaining)
    elif args.scheduler == "poly":
        schedule = PolynomialLR(optimizer, total_iters=remaining, power=0.9)
    else:
        raise ValueError(f"Unknown scheduler: {args.scheduler}")
    if not warmup:
        return schedule
    linear = LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
    return SequentialLR(optimizer, [linear, schedule], milestones=[warmup])
