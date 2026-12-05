"""Restore segmentation models from current and legacy checkpoints."""

import torch

from src.models import build_model


def load_evaluation_model(path, legacy_config=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "config" in checkpoint:
        if legacy_config is not None:
            raise ValueError("This checkpoint already contains its config")
        config = checkpoint["config"]
    else:
        if legacy_config is None:
            raise ValueError("Checkpoint has no config. Supply --legacy-config with the original run YAML")
        import yaml

        config = yaml.safe_load(legacy_config.read_text(encoding="utf-8"))
        if config.get("encoder") not in ("resnet50", "transunet"):
            raise ValueError("Expected a legacy ResNet50 or TransUNet config")
    model = build_model(config, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    metadata = {"checkpoint_epoch": checkpoint["epoch"]}
    if "best_val_dice" in checkpoint:
        metadata["best_val_dice"] = checkpoint["best_val_dice"]
    elif legacy_config is not None:
        metadata["checkpoint_val_dice"] = checkpoint["metrics"]["validation"]["dice"]
    return model.eval(), config, metadata
