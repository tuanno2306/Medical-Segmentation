import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_training_history(history_path, output_dir):
    history_path = Path(history_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(history_path)

    plots = {
        "loss": ("train_loss", "val_loss", "Loss"),
        "dice": ("train_dice", "val_dice", "Dice"),
        "iou": ("train_iou", "val_iou", "IoU"),
        "precision": ("train_precision", "val_precision", "Precision"),
        "recall": ("train_recall", "val_recall", "Recall"),
    }

    for name, (train_col, val_col, title) in plots.items():
        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(df["epoch"], df[train_col], label="Training")
        ax.plot(df["epoch"], df[val_col], label="Validation")

        ax.set_title(f"Training and Validation {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_dir / f"{name}_curve.png", dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(df["epoch"], df["best_val_dice"], label="Best Val Dice")
    ax.plot(df["epoch"], df["best_val_iou"], label="Best Val IoU")

    ax.set_title("Best Validation Metrics")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "best_metrics_curve.png", dpi=300)
    plt.close(fig)

    if "learning_rate" in df.columns:
        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(df["epoch"], df["learning_rate"], label="Learning Rate")

        ax.set_title("Learning Rate Schedule")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_dir / "learning_rate_curve.png", dpi=300)
        plt.close(fig)

    print(f"Plots saved to: {output_dir}")