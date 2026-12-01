"""Model registry, factory, and exports."""

from typing import Any

import torch.nn as nn

from src.models.blocks import ConvBlock, DecoderBlock
from src.models.pretrained_unet import ResNet34UNet
from src.models.segformer import SegFormer


def build_model(model_cfg: dict[str, Any]) -> nn.Module:
    """Instantiate a segmentation model from a config dictionary."""
    name = model_cfg["name"].lower()
    if name == "resnet34_unet":
        return ResNet34UNet(
            in_channels=model_cfg.get("in_channels", 3),
            num_classes=model_cfg.get("num_classes", 1),
            pretrained=model_cfg.get("pretrained", True),
            freeze_encoder=model_cfg.get("freeze_encoder", False),
            bilinear=model_cfg.get("bilinear", True),
            dropout=model_cfg.get("dropout", 0.0),
        )
    if name == "segformer":
        return SegFormer(
            backbone=model_cfg.get("backbone", "nvidia/mit-b2"),
            in_channels=model_cfg.get("in_channels", 3),
            num_classes=model_cfg.get("num_classes", 1),
            pretrained=model_cfg.get("pretrained", True),
            freeze_encoder=model_cfg.get("freeze_encoder", False),
            dropout=model_cfg.get("dropout", 0.0),
        )
    raise ValueError(f"Unsupported model name: {model_cfg['name']!r}")


__all__ = ["ConvBlock", "DecoderBlock", "ResNet34UNet", "SegFormer", "build_model"]
