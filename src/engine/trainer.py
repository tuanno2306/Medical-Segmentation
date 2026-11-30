import csv
import json
from pathlib import Path

import torch
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from src.engine.losses import CombinedLoss
from src.metrics.segmentation_metrics import SegmentationMetrics
from src.utils.checkpoint import save_checkpoint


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

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode=config["scheduler"]["mode"],
            factor=config["scheduler"]["factor"],
            patience=config["scheduler"]["patience"],
            min_lr=config["scheduler"]["min_lr"]
        )

        self.use_amp = device.type == "cuda"
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        self.patience = config["training"]["patience"]
        self.epochs_without_improvement = 0

        self.best_dice = -1.0
        self.best_iou = -1.0
        self.best_dice_epoch = 0
        self.best_iou_epoch = 0

        self.output_dir = Path(config["output_dir"])
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.log_dir = self.output_dir / "logs"

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.best_model_path = self.checkpoint_dir / "best_unet.pth"
        self.best_iou_model_path = self.checkpoint_dir / "best_iou_unet.pth"
        self.last_model_path = self.checkpoint_dir / "last_unet.pth"

        self.history_path = self.log_dir / "history.csv"
        self.best_metrics_path = self.output_dir / "best_metrics.json"

        self.history = []

    def run_epoch(self, loader, training):
        if training:
            self.model.train()
            description = "Training"
        else:
            self.model.eval()
            description = "Validation"

        total_loss = 0.0
        total_samples = 0

        metrics = SegmentationMetrics(threshold=0.5)

        progress = tqdm(loader, desc=description)

        for images, masks in progress:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            if training:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(training):
                with autocast(
                    device_type=self.device.type,
                    enabled=self.use_amp
                ):
                    logits = self.model(images)
                    loss = self.criterion(logits, masks)

                if training:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            metrics.update(logits.detach(), masks)

            progress.set_postfix(loss=f"{loss.item():.4f}")

        results = metrics.compute()
        results["loss"] = total_loss / total_samples

        return results

    def save_history(self):
        if not self.history:
            return

        with open(
            self.history_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=self.history[0].keys()
            )
            writer.writeheader()
            writer.writerows(self.history)

    def save_best_metrics(self):
        data = {
            "best_val_dice": self.best_dice,
            "best_val_dice_epoch": self.best_dice_epoch,
            "best_val_iou": self.best_iou,
            "best_val_iou_epoch": self.best_iou_epoch
        }

        with open(
            self.best_metrics_path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(data, f, indent=4)

    def checkpoint_state(self, epoch):
        return {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_dice": self.best_dice,
            "best_iou": self.best_iou,
            "best_dice_epoch": self.best_dice_epoch,
            "best_iou_epoch": self.best_iou_epoch,
            "config": self.config
        }

    def fit(self, epochs):
        for epoch in range(1, epochs + 1):
            print(f"\nEpoch {epoch}/{epochs}")

            train_metrics = self.run_epoch(
                self.train_loader,
                training=True
            )

            val_metrics = self.run_epoch(
                self.val_loader,
                training=False
            )
            self.scheduler.step(val_metrics["dice"])

            current_lr = self.optimizer.param_groups[0]["lr"]

            print(
                f"Learning Rate: {current_lr:.8f}"
                f"Train | Loss: {train_metrics['loss']:.4f} "
                f"Dice: {train_metrics['dice']:.4f} "
                f"IoU: {train_metrics['iou']:.4f} "
                f"Precision: {train_metrics['precision']:.4f} "
                f"Recall: {train_metrics['recall']:.4f}"
            )

            print(
                f"Val   | Loss: {val_metrics['loss']:.4f} "
                f"Dice: {val_metrics['dice']:.4f} "
                f"IoU: {val_metrics['iou']:.4f} "
                f"Precision: {val_metrics['precision']:.4f} "
                f"Recall: {val_metrics['recall']:.4f}"
            )

            improved_dice = val_metrics["dice"] > self.best_dice
            improved_iou = val_metrics["iou"] > self.best_iou

            if improved_dice:
                self.best_dice = val_metrics["dice"]
                self.best_dice_epoch = epoch
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1

            if improved_iou:
                self.best_iou = val_metrics["iou"]
                self.best_iou_epoch = epoch

            row = {
                "epoch": epoch,
                "learning_rate": current_lr,
                "train_loss": train_metrics["loss"],
                "train_dice": train_metrics["dice"],
                "train_iou": train_metrics["iou"],
                "train_precision": train_metrics["precision"],
                "train_recall": train_metrics["recall"],
                "val_loss": val_metrics["loss"],
                "val_dice": val_metrics["dice"],
                "val_iou": val_metrics["iou"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "best_val_dice": self.best_dice,
                "best_val_dice_epoch": self.best_dice_epoch,
                "best_val_iou": self.best_iou,
                "best_val_iou_epoch": self.best_iou_epoch
            }

            self.history.append(row)
            self.save_history()

            state = self.checkpoint_state(epoch)

            save_checkpoint(state, self.last_model_path)

            if improved_dice:
                save_checkpoint(state, self.best_model_path)
                print(f"Saved best Dice checkpoint: {self.best_dice:.4f}")

            if improved_iou:
                save_checkpoint(state, self.best_iou_model_path)
                print(f"Saved best IoU checkpoint: {self.best_iou:.4f}")

            self.save_best_metrics()

            if self.epochs_without_improvement >= self.patience:
                print("Early stopping triggered.")
                break

        print("\nTraining completed.")
        print(
            f"Best Val Dice: {self.best_dice:.4f} "
            f"(Epoch {self.best_dice_epoch})"
        )
        print(
            f"Best Val IoU: {self.best_iou:.4f} "
            f"(Epoch {self.best_iou_epoch})"
        )
        print(f"History saved to: {self.history_path}")