import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from src.engine.comparison_metrics import batch_segmentation_metrics


class ComparisonTrainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device,
        output_dir,
        learning_rate=1e-4,
        threshold=0.5
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0
        )

        self.threshold = threshold
        self.best_val_dice = -1.0
        self.best_epoch = None

    def run_epoch(self, loader, training):
        self.model.train(training)

        totals = {
            "loss": 0.0,
            "dice": 0.0,
            "iou": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0
        }

        total_samples = 0

        progress = tqdm(
            loader,
            desc="Train" if training else "Validation"
        )

        for images, masks in progress:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            if training:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(training):
                logits = self.model(images)
                loss = self.criterion(logits, masks)

                if training:
                    loss.backward()
                    self.optimizer.step()

            metrics = batch_segmentation_metrics(
                logits.detach(),
                masks,
                threshold=self.threshold
            )

            batch_size = images.size(0)

            totals["loss"] += loss.item() * batch_size

            for key in ("dice", "iou", "precision", "recall"):
                totals[key] += metrics[key].sum().item()

            for key in ("tp", "fp", "fn", "tn"):
                totals[key] += metrics[key].sum().item()

            total_samples += batch_size
            progress.set_postfix(loss=f"{loss.item():.4f}")

        for key in ("loss", "dice", "iou", "precision", "recall"):
            totals[key] /= total_samples

        return totals

    def save_checkpoint(self, path, epoch, metrics):
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "metrics": metrics
            },
            path
        )

    def train(self, epochs=60, wandb_run=None):
        history_path = self.output_dir / "history.csv"

        fields = [
            "epoch",
            "learning_rate",
            "epoch_time",
            "peak_gpu_memory_gb",
            *[
                f"{split}_{metric}"
                for split in ("train", "val")
                for metric in (
                    "loss", "dice", "iou",
                    "precision", "recall",
                    "tp", "fp", "fn", "tn"
                )
            ]
        ]

        with open(
            history_path, "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()

            for epoch in range(1, epochs + 1):
                print(f"\nEpoch {epoch}/{epochs}")

                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()

                start_time = time.perf_counter()

                train_metrics = self.run_epoch(
                    self.train_loader,
                    training=True
                )

                val_metrics = self.run_epoch(
                    self.val_loader,
                    training=False
                )

                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                    peak_memory = (
                        torch.cuda.max_memory_allocated() / 1024**3
                    )
                else:
                    peak_memory = 0.0

                epoch_time = time.perf_counter() - start_time
                learning_rate = self.optimizer.param_groups[0]["lr"]

                row = {
                    "epoch": epoch,
                    "learning_rate": learning_rate,
                    "epoch_time": epoch_time,
                    "peak_gpu_memory_gb": peak_memory
                }

                for split, metrics in (
                    ("train", train_metrics),
                    ("val", val_metrics)
                ):
                    for key, value in metrics.items():
                        row[f"{split}_{key}"] = value

                writer.writerow(row)
                f.flush()

                checkpoint_metrics = {
                    "train": train_metrics,
                    "validation": val_metrics,
                    "learning_rate": learning_rate,
                    "epoch_time": epoch_time,
                    "peak_gpu_memory_gb": peak_memory
                }

                self.save_checkpoint(
                    self.output_dir / "last.pth",
                    epoch,
                    checkpoint_metrics
                )

                is_best = val_metrics["dice"] > self.best_val_dice

                if is_best:
                    self.best_val_dice = val_metrics["dice"]
                    self.best_epoch = epoch

                    self.save_checkpoint(
                        self.output_dir / "best.pth",
                        epoch,
                        checkpoint_metrics
                    )

                if wandb_run is not None:
                    wandb_metrics = {
                        key: value
                        for key, value in row.items()
                        if key != "epoch"
                    }
                    wandb_run.log(wandb_metrics, step=epoch)

                print(
                    f"Train Dice: {train_metrics['dice']:.4f} | "
                    f"Train Precision: {train_metrics['precision']:.4f} | "
                    f"Train Recall: {train_metrics['recall']:.4f}"
                )

                print(
                    f"Val Dice: {val_metrics['dice']:.4f} | "
                    f"Val IoU: {val_metrics['iou']:.4f} | "
                    f"Val Precision: {val_metrics['precision']:.4f} | "
                    f"Val Recall: {val_metrics['recall']:.4f}"
                )

                print(
                    f"LR: {learning_rate:.2e} | "
                    f"Time: {epoch_time:.2f}s | "
                    f"Peak VRAM: {peak_memory:.2f} GB"
                    f"{' | BEST' if is_best else ''}"
                )

        summary = {
            "best_epoch": self.best_epoch,
            "best_val_dice": self.best_val_dice,
            "total_epochs": epochs
        }

        with open(
            self.output_dir / "training_summary.json",
            "w",
            encoding="utf-8"
        ) as f:
            import json
            json.dump(summary, f, indent=4)

        print(f"\nBest epoch: {self.best_epoch}")
        print(f"Best validation Dice: {self.best_val_dice:.4f}")
        print(f"Saved to: {self.output_dir}")
