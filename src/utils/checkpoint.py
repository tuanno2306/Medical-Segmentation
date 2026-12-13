"""Restore segmentation models from current and legacy checkpoints."""

import torch

from src.models import build_model
from src.models.segformer_checkpoint import convert_state_names


def load_evaluation_model(path, legacy_config=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "config" in checkpoint:
        if legacy_config is not None:
            raise ValueError("This checkpoint already contains its config")
        config = checkpoint["config"]
    else:
        if legacy_config is None:
            raise ValueError(
                "Checkpoint has no config. Supply --legacy-config with the original run YAML"
            )
        import yaml

        config = yaml.safe_load(legacy_config.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or "encoder" not in config:
            raise ValueError("Expected a resolved legacy config with an encoder")
    model = build_model(config, pretrained=False)
    state = checkpoint["model_state_dict"]
    if config["encoder"].startswith("segformer-") and any(".stages." in key for key in state):
        state = convert_state_names(state)
    model.load_state_dict(state, strict=True)
    metadata = {"checkpoint_epoch": checkpoint["epoch"]}
    if "best_val_dice" in checkpoint:
        metadata["best_val_dice"] = checkpoint["best_val_dice"]
    elif "best_score" in checkpoint:
        metadata["legacy_best_score"] = checkpoint["best_score"]
    elif "dice" in checkpoint.get("metrics", {}).get("validation", {}):
        metadata["checkpoint_val_dice"] = checkpoint["metrics"]["validation"]["dice"]
    return model.eval(), config, metadata
