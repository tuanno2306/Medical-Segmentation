"""Unit tests for ResNet34UNet, WandbLogger, and training/evaluation integration."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.engine.losses import BCEDiceLoss, DiceLoss, FocalLoss, build_loss
from src.engine.trainer import Trainer
from src.models import ResNet34UNet, SegFormer, build_model
from src.utils.logger import WandbLogger


@pytest.mark.parametrize(
    "in_channels,num_classes,height,width,bilinear",
    [
        (3, 1, 256, 256, True),
        (3, 3, 352, 352, False),
        (1, 1, 256, 256, True),
        (3, 1, 250, 250, True),  # Non-multiple of 32
    ],
)
def test_resnet34_unet_output_shape(
    in_channels: int, num_classes: int, height: int, width: int, bilinear: bool
) -> None:
    model = ResNet34UNet(
        in_channels=in_channels,
        num_classes=num_classes,
        pretrained=False,
        bilinear=bilinear,
    )
    x = torch.randn(2, in_channels, height, width)
    out = model(x)
    assert out.shape == (2, num_classes, height, width)


def test_freeze_and_unfreeze_encoder() -> None:
    model = ResNet34UNet(pretrained=False, freeze_encoder=True)
    x = torch.randn(1, 3, 128, 128)
    loss = model(x).sum()
    loss.backward()

    for module in model._encoder_modules():
        for param in module.parameters():
            assert not param.requires_grad
            assert param.grad is None

    for module in model._decoder_modules():
        for param in module.parameters():
            assert param.requires_grad
            assert param.grad is not None

    model.unfreeze_encoder()
    for module in model._encoder_modules():
        for param in module.parameters():
            assert param.requires_grad

    groups = model.get_param_groups(encoder_lr=1e-4, decoder_lr=5e-4)
    assert len(groups) == 2
    assert groups[0]["lr"] == 1e-4
    assert groups[1]["lr"] == 5e-4


def test_wandb_logger_disabled() -> None:
    logger = WandbLogger(enabled=False)
    assert not logger.enabled
    assert logger.run is None
    logger.log_metrics({"train/loss": 0.5}, step=1)
    logger.log_best_val({"dice": 0.8}, step=1)
    logger.log_test_metrics({"loss": 0.2, "dice": 0.85})
    logger.finish()


@patch("src.utils.logger.wandb")
def test_wandb_logger_project_and_metric_namespaces(mock_wandb: MagicMock) -> None:
    mock_run = MagicMock()
    mock_run.summary = {}
    mock_wandb.init.return_value = mock_run

    logger = WandbLogger(
        entity="noct2306-uet",
        project="BTL_DL_2026",
        run_name="resnet34-unet-test",
        config={"epochs": 1},
        enabled=True,
    )
    mock_wandb.init.assert_called_once_with(
        entity="noct2306-uet",
        project="BTL_DL_2026",
        name="resnet34-unet-test",
        config={"epochs": 1},
        tags=[],
    )

    logger.log_best_val({"dice": 0.82, "loss": 0.18}, step=3)
    mock_wandb.log.assert_called_with(
        {"best_val/dice": 0.82, "best_val/loss": 0.18}, step=3
    )
    assert mock_run.summary["best_val/dice"] == 0.82

    test_metrics = {
        "loss": 0.2,
        "dice": 0.81,
        "iou": 0.70,
        "precision": 0.84,
        "recall": 0.79,
        "accuracy": 0.95,
    }
    logger.log_test_metrics(test_metrics)
    logged_test = mock_wandb.log.call_args.args[0]
    assert set(logged_test.keys()) == {
        "test/loss",
        "test/dice",
        "test/iou",
        "test/precision",
        "test/recall",
        "test/accuracy",
    }

    logger.finish()
    mock_wandb.finish.assert_called_once()


def test_trainer_smoke_with_synthetic_data(tmp_path: Path) -> None:
    model = ResNet34UNet(pretrained=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = BCEDiceLoss()
    logger = WandbLogger(enabled=False)

    imgs = torch.randn(4, 3, 64, 64)
    masks = (torch.rand(4, 1, 64, 64) > 0.5).float()
    loader = DataLoader(TensorDataset(imgs, masks), batch_size=2)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=torch.device("cpu"),
        logger=logger,
        checkpoint_dir=tmp_path,
        log_image_every_n_epochs=0,
    )
    best_ckpt = trainer.fit(train_loader=loader, val_loader=loader, epochs=1)
    assert best_ckpt.exists()


def test_trainer_early_stopping(tmp_path: Path) -> None:
    model = ResNet34UNet(pretrained=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = BCEDiceLoss()
    logger = WandbLogger(enabled=False)

    imgs = torch.randn(2, 3, 64, 64)
    masks = (torch.rand(2, 1, 64, 64) > 0.5).float()
    loader = DataLoader(TensorDataset(imgs, masks), batch_size=2)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=torch.device("cpu"),
        logger=logger,
        checkpoint_dir=tmp_path,
        log_image_every_n_epochs=0,
        early_stopping_patience=3,
    )

    fixed_val = {
        "loss": 0.5,
        "dice": 0.5,
        "iou": 0.33,
        "precision": 0.5,
        "recall": 0.5,
        "accuracy": 0.5,
    }
    trainer.evaluator.evaluate = MagicMock(return_value=(fixed_val, None))
    trainer.fit(train_loader=loader, val_loader=loader, epochs=10)

    # Epoch 1 sets best_val_dice=0.5, then 3 non-improving epochs (2, 3, 4) trigger early stop
    assert trainer.evaluator.evaluate.call_count == 4


def test_build_loss() -> None:
    assert isinstance(build_loss("bce"), torch.nn.BCEWithLogitsLoss)
    assert isinstance(build_loss("dice"), DiceLoss)
    assert isinstance(build_loss("bce_dice"), BCEDiceLoss)
    focal = build_loss("focal", focal_alpha=0.25, focal_gamma=2.0)
    assert isinstance(focal, FocalLoss)
    assert focal.alpha == 0.25
    assert focal.gamma == 2.0
    with pytest.raises(ValueError):
        build_loss("unknown_loss")


def test_focal_loss_properties() -> None:
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    targets = (torch.rand(2, 1, 16, 16) > 0.5).float()

    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    loss = criterion(logits, targets)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    # With alpha=None and gamma=0.0, FocalLoss reduces exactly to BCEWithLogitsLoss
    focal_as_bce = FocalLoss(alpha=None, gamma=0.0)
    bce = torch.nn.BCEWithLogitsLoss()
    assert torch.allclose(
        focal_as_bce(logits.detach(), targets),
        bce(logits.detach(), targets),
        atol=1e-6,
    )

    # Higher gamma suppresses easy (confident correct) examples relative to hard examples
    easy_logits = torch.tensor([[[[5.0]]]])
    hard_logits = torch.tensor([[[[-2.0]]]])
    pos_target = torch.tensor([[[[1.0]]]])
    fl_g0 = FocalLoss(alpha=None, gamma=0.0)
    fl_g2 = FocalLoss(alpha=None, gamma=2.0)
    ratio_g0 = (fl_g0(easy_logits, pos_target) / fl_g0(hard_logits, pos_target)).item()
    ratio_g2 = (fl_g2(easy_logits, pos_target) / fl_g2(hard_logits, pos_target)).item()
    assert ratio_g2 < ratio_g0


@pytest.mark.parametrize(
    "config_name,expected_loss,expected_cls",
    [
        ("segformer_b4_dice.yaml", "dice", DiceLoss),
        ("segformer_b4_focal.yaml", "focal", FocalLoss),
    ],
)
def test_segformer_b4_loss_configs(
    config_name: str, expected_loss: str, expected_cls: type[torch.nn.Module]
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg_path = repo_root / "configs" / config_name
    assert cfg_path.exists()

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["model"]["name"] == "segformer"
    assert cfg["model"]["backbone"] == "nvidia/mit-b4"
    assert cfg["model"]["dropout"] == 0.0
    assert cfg["data"]["image_size"] == 256
    assert cfg["data"]["batch_size"] == 4
    assert cfg["data"]["seed"] == 42
    assert cfg["training"]["epochs"] == 60
    assert cfg["training"]["encoder_lr"] == 1.0e-4
    assert cfg["training"]["decoder_lr"] == 1.0e-4
    assert cfg["training"]["weight_decay"] == 0.0
    assert cfg["training"]["early_stopping_patience"] == 10
    assert cfg["training"]["loss"] == expected_loss

    criterion = build_loss(
        loss_name=cfg["training"]["loss"],
        bce_weight=cfg["training"].get("bce_weight", 0.5),
        dice_weight=cfg["training"].get("dice_weight", 0.5),
        focal_alpha=cfg["training"].get("focal_alpha", 0.25),
        focal_gamma=cfg["training"].get("focal_gamma", 2.0),
    )
    assert isinstance(criterion, expected_cls)


@pytest.mark.parametrize(
    "in_channels,num_classes,height,width",
    [
        (3, 1, 256, 256),
        (3, 3, 352, 352),
        (1, 1, 256, 256),
        (3, 1, 250, 250),  # Non-multiple of 32
    ],
)
def test_segformer_output_shape(
    in_channels: int, num_classes: int, height: int, width: int
) -> None:
    model = SegFormer(
        backbone="nvidia/mit-b0",
        in_channels=in_channels,
        num_classes=num_classes,
        pretrained=False,
    )
    x = torch.randn(2, in_channels, height, width)
    out = model(x)
    assert out.shape == (2, num_classes, height, width)


def test_segformer_freeze_unfreeze_and_param_groups() -> None:
    model = SegFormer(
        backbone="nvidia/mit-b0", pretrained=False, freeze_encoder=True
    )
    x = torch.randn(1, 3, 128, 128)
    loss = model(x).sum()
    loss.backward()

    for module in model._encoder_modules():
        for param in module.parameters():
            assert not param.requires_grad
            assert param.grad is None

    for module in model._decoder_modules():
        for param in module.parameters():
            assert param.requires_grad
            assert param.grad is not None

    model.unfreeze_encoder()
    for module in model._encoder_modules():
        for param in module.parameters():
            assert param.requires_grad

    groups = model.get_param_groups(encoder_lr=1e-4, decoder_lr=5e-4)
    assert len(groups) == 2
    assert groups[0]["lr"] == 1e-4
    assert groups[1]["lr"] == 5e-4


def test_build_model_factory() -> None:
    unet = build_model({"name": "resnet34_unet", "pretrained": False})
    assert isinstance(unet, ResNet34UNet)

    segformer = build_model(
        {"name": "segformer", "backbone": "nvidia/mit-b0", "pretrained": False}
    )
    assert isinstance(segformer, SegFormer)

    with pytest.raises(ValueError):
        build_model({"name": "unknown_model"})


def test_segformer_trainer_smoke(tmp_path: Path) -> None:
    model = SegFormer(backbone="nvidia/mit-b0", pretrained=False)
    optimizer = torch.optim.AdamW(
        model.get_param_groups(encoder_lr=1e-4, decoder_lr=1e-3)
    )
    criterion = BCEDiceLoss()
    logger = WandbLogger(enabled=False)

    imgs = torch.randn(4, 3, 64, 64)
    masks = (torch.rand(4, 1, 64, 64) > 0.5).float()
    loader = DataLoader(TensorDataset(imgs, masks), batch_size=2)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=torch.device("cpu"),
        logger=logger,
        checkpoint_dir=tmp_path,
        log_image_every_n_epochs=0,
    )
    best_ckpt = trainer.fit(train_loader=loader, val_loader=loader, epochs=1)
    assert best_ckpt.exists()
