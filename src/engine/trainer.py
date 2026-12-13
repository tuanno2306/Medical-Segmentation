"""Train with validation-only checkpoint selection."""

import json
import math
from pathlib import Path

import torch

from src.metrics.segmentation_metrics import segmentation_scores


def run_epoch(model, loader, criterion, device, optimizer=None, threshold=0.5):
    """Train if optimizer is provided, otherwise validate; average per image."""
    training = optimizer is not None
    model.train(training)
    loss_sum = dice_sum = iou_sum = 0.0
    count = 0
    with torch.set_grad_enabled(training):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            if training:
                loss.backward()
                optimizer.step()
            dice, iou = segmentation_scores(logits.detach(), masks, threshold)
            batch_size = images.size(0)
            loss_sum += loss.item() * batch_size
            dice_sum += dice.sum().item()
            iou_sum += iou.sum().item()
            count += batch_size
    if not count:
        raise ValueError("Dataset is empty")
    return {"loss": loss_sum / count, "dice": dice_sum / count, "iou": iou_sum / count}


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    """Keep the previous checkpoint usable if a write is interrupted."""
    pending = path.with_suffix(".tmp")
    try:
        torch.save(checkpoint, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def fit(
    model, loaders, criterion, optimizer, scheduler, config, device, output_dir, run=None
) -> None:
    """Train and save the first checkpoint attaining the best validation Dice."""
    epochs = config["epochs"]
    threshold = config["threshold"]
    patience = config["early_stopping_patience"]
    best_dice, stale = -1.0, 0
    history_path = output_dir / "history.jsonl"
    history_path.touch(exist_ok=False)
    for epoch in range(1, epochs + 1):
        train = run_epoch(
            model, loaders["train"], criterion, device, optimizer, threshold=threshold
        )
        val = run_epoch(model, loaders["val"], criterion, device, threshold=threshold)
        metrics = {
            **{f"train/{k}": v for k, v in train.items()},
            **{f"val/{k}": v for k, v in val.items()},
        }
        for index, group in enumerate(optimizer.param_groups):
            metrics[f"lr/group_{index}"] = group["lr"]
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"Non-finite metrics at epoch {epoch}")
        line = " ".join(f"{key}={value:.4f}" for key, value in metrics.items())
        with history_path.open("a", encoding="utf-8") as history:
            history.write(json.dumps({"epoch": epoch, **metrics}) + "\n")
        print(f"Epoch {epoch}/{epochs} {line}", flush=True)
        if run is not None:
            run.log(metrics, step=epoch)
        improved = val["dice"] > best_dice
        best_dice = max(best_dice, val["dice"])
        stale = 0 if improved else stale + 1
        if scheduler is not None:
            scheduler.step()
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_dice": best_dice,
            "config": config,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        }
        save_checkpoint(checkpoint, output_dir / "last.pt")
        if improved:
            save_checkpoint(checkpoint, output_dir / "best.pt")
        if patience and stale >= patience:
            break
