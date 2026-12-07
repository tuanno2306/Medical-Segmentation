"""Unit tests for training CLI argument parsing, overrides, and schedulers."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from scripts.train import apply_cli_overrides, build_scheduler, parse_args
from src.engine.trainer import Trainer


def _load_base_cfg() -> dict:
    with open("configs/segformer_b4_bce.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_cli_accepts_hyphen_and_underscore_flags() -> None:
    # Exact flag style user ran on Kaggle (underscores)
    args = parse_args(
        [
            "--config",
            "configs/segformer_b4_bce.yaml",
            "--epochs",
            "1",
            "--run_name",
            "test1",
            "--encoder_lr",
            "3.0e-5",
            "--decoder_lr",
            "3.0e-4",
            "--weight_decay",
            "1e-2",
            "--dropout",
            "0.1",
            "--batch_size",
            "8",
            "--image_size",
            "352",
            "--scheduler",
            "cosine_warmup",
            "--warmup_epochs",
            "5",
            "--grad_accum_steps",
            "2",
            "--amp",
            "--seed",
            "123",
            "--split_seed",
            "42",
            "--patience",
            "15",
            "--tags",
            "grid-search",
            "stage-1",
            "bce",
            "--no_wandb",
        ]
    )

    cfg = apply_cli_overrides(_load_base_cfg(), args)
    assert cfg["model"]["backbone"] == "nvidia/mit-b4"
    assert cfg["model"]["dropout"] == pytest.approx(0.1)
    assert cfg["data"]["batch_size"] == 8
    assert cfg["data"]["image_size"] == 352
    assert cfg["data"]["seed"] == 123
    assert cfg["data"]["split_seed"] == 42
    assert cfg["training"]["epochs"] == 1
    assert cfg["training"]["encoder_lr"] == pytest.approx(3.0e-5)
    assert cfg["training"]["decoder_lr"] == pytest.approx(3.0e-4)
    assert cfg["training"]["weight_decay"] == pytest.approx(1.0e-2)
    assert cfg["training"]["scheduler"] == "cosine_warmup"
    assert cfg["training"]["warmup_epochs"] == 5
    assert cfg["training"]["grad_accum_steps"] == 2
    assert cfg["training"]["use_amp"] is True
    assert cfg["training"]["early_stopping_patience"] == 15
    assert cfg["training"]["checkpoint_dir"] == "outputs/checkpoints/test1"
    assert cfg["wandb"]["run_name"] == "test1"
    assert cfg["wandb"]["enabled"] is False
    assert cfg["wandb"]["tags"] == ["segformer", "mit-b4", "pretrained", "bce", "grid-search", "stage-1"]


def test_seed_override_preserves_existing_split_seed() -> None:
    args = parse_args(["--seed", "2026"])
    cfg = apply_cli_overrides(_load_base_cfg(), args)
    assert cfg["data"]["seed"] == 2026
    assert cfg["data"]["split_seed"] == 42


def test_explicit_checkpoint_dir_takes_precedence() -> None:
    args = parse_args(["--run-name", "runA", "--checkpoint-dir", "outputs/custom"])
    cfg = apply_cli_overrides(_load_base_cfg(), args)
    assert cfg["training"]["checkpoint_dir"] == "outputs/custom"


def test_augmentation_cli_override() -> None:
    args = parse_args(["--aug", "polyp_full", "--eval-external"])
    cfg = apply_cli_overrides(_load_base_cfg(), args)
    assert cfg["data"]["augmentation"] == "polyp_full"
    assert cfg["external_test"]["enabled"] is True

    args_off = parse_args(["--no-eval-external"])
    cfg_off = apply_cli_overrides(cfg, args_off)
    assert cfg_off["external_test"]["enabled"] is False


@pytest.mark.parametrize(
    "sched_name,epochs,warmup_epochs",
    [
        ("cosine", 60, 0),
        ("cosine_warmup", 60, 5),
        ("cosine_warmup", 1, 5),
        ("poly", 60, 0),
        ("poly", 60, 5),
        ("poly", 1, 5),
    ],
)
def test_build_scheduler_steps_cleanly(
    sched_name: str, epochs: int, warmup_epochs: int
) -> None:
    param = nn.Parameter(torch.randn(4, 4))
    optimizer = torch.optim.AdamW([param], lr=1e-4)
    scheduler = build_scheduler(
        optimizer,
        {
            "epochs": epochs,
            "scheduler": sched_name,
            "warmup_epochs": warmup_epochs,
            "poly_power": 0.9,
        },
    )
    for _ in range(epochs):
        optimizer.step()
        scheduler.step()


def test_trainer_grad_accum_runs_on_cpu(tmp_path: Path) -> None:
    model = nn.Conv2d(3, 1, kernel_size=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    images = torch.randn(5, 3, 16, 16)
    masks = torch.randint(0, 2, (5, 1, 16, 16)).float()
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path,
        log_image_every_n_epochs=0,
        grad_accum_steps=2,
        use_amp=True,  # safely falls back to disabled on CPU
    )
    best_ckpt = trainer.fit(train_loader=loader, val_loader=loader, epochs=1)
    assert best_ckpt.exists()
