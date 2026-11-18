import torch
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from src.engine.losses import CombinedLoss
from src.metrics.segmentation_metrics import dice_score, iou_score
from src.utils.checkpoint import save_checkpoint

import csv
from pathlib import Path

class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        config,
        device
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        

        self.criterion = CombinedLoss(
            bce_weight=config["loss"]["bce_weight"],
            focal_weight=config["loss"]["focal_weight"],
            alpha=config["loss"]["alpha"],
            gamma=config["loss"]["gamma"]
        )

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"]
        )

        self.use_amp = device.type == "cuda"
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        self.best_dice = 0.0
        self.patience = config["training"]["patience"]
        self.epochs_without_improvement = 0

        self.save_dir = config["checkpoint"]["save_dir"]
        self.best_model_path = (
            f'{self.save_dir}/{config["checkpoint"]["best_model"]}'
        )

        self.log_dir = Path("outputs/logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.history_path = self.log_dir / "history.csv"

        self.history = []

    def train_one_epoch(self):
        self.model.train()

        total_loss = 0.0
        total_dice = 0.0
        total_iou = 0.0

        progress = tqdm(self.train_loader, desc="Training")

        for images, masks in progress:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(
                device_type=self.device.type,
                enabled=self.use_amp
            ):
                logits = self.model(images)
                loss = self.criterion(logits, masks)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size
            total_dice += dice_score(logits.detach(), masks).item() * batch_size
            total_iou += iou_score(logits.detach(), masks).item() * batch_size

            progress.set_postfix(loss=f"{loss.item():.4f}")

        n = len(self.train_loader.dataset)

        return {
            "loss": total_loss / n,
            "dice": total_dice / n,
            "iou": total_iou / n
        }

    @torch.no_grad()
    def validate(self):
        self.model.eval()

        total_loss = 0.0
        total_dice = 0.0
        total_iou = 0.0

        progress = tqdm(self.val_loader, desc="Validation")

        for images, masks in progress:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            with autocast(
                device_type=self.device.type,
                enabled=self.use_amp
            ):
                logits = self.model(images)
                loss = self.criterion(logits, masks)

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size
            total_dice += dice_score(logits, masks).item() * batch_size
            total_iou += iou_score(logits, masks).item() * batch_size

            progress.set_postfix(loss=f"{loss.item():.4f}")

        n = len(self.val_loader.dataset)

        return {
            "loss": total_loss / n,
            "dice": total_dice / n,
            "iou": total_iou / n
        }
    
    def fit(self, epochs):
        for epoch in range(1, epochs + 1):
            print(f"\nEpoch {epoch}/{epochs}")

            train_metrics = self.train_one_epoch()
            val_metrics = self.validate()

            print(
                f"Train | Loss: {train_metrics['loss']:.4f} "
                f"Dice: {train_metrics['dice']:.4f} "
                f"IoU: {train_metrics['iou']:.4f}"
            )

            print(
                f"Val   | Loss: {val_metrics['loss']:.4f} "
                f"Dice: {val_metrics['dice']:.4f} "
                f"IoU: {val_metrics['iou']:.4f}"
            )

            self.history.append({
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_dice": train_metrics["dice"],
                "train_iou": train_metrics["iou"],
                "val_loss": val_metrics["loss"],
                "val_dice": val_metrics["dice"],
                "val_iou": val_metrics["iou"]
            })

            with open(self.history_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=self.history[0].keys()
                )
                writer.writeheader()
                writer.writerows(self.history)

            if val_metrics["dice"] > self.best_dice:
                self.best_dice = val_metrics["dice"]
                self.epochs_without_improvement = 0

                save_checkpoint(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "best_dice": self.best_dice,
                        "config": self.config
                    },
                    self.best_model_path
                )

                print(f"Saved best model. Dice: {self.best_dice:.4f}")

            else:
                self.epochs_without_improvement += 1

            if self.epochs_without_improvement >= self.patience:
                print("Early stopping triggered.")
                break

        print(f"\nBest Validation Dice: {self.best_dice:.4f}")
        print(f"Training history saved to: {self.history_path}")

