from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main():
    history_path = Path("outputs/logs/history.csv")
    output_dir = Path("outputs/plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(history_path)

    best_idx = df["val_dice"].idxmax()
    best_epoch = int(df.loc[best_idx, "epoch"])

    metrics = [
        ("loss", "Loss", "Loss"),
        ("dice", "Dice Score", "Dice"),
        ("iou", "IoU Score", "IoU")
    ]

    for metric, title, filename in metrics:
        plt.figure(figsize=(9, 5))

        plt.plot(
            df["epoch"],
            df[f"train_{metric}"],
            label=f"Train {metric.upper()}",
            linewidth=2
        )

        plt.plot(
            df["epoch"],
            df[f"val_{metric}"],
            label=f"Validation {metric.upper()}",
            linewidth=2
        )

        if metric != "loss":
            plt.axvline(
                best_epoch,
                linestyle="--",
                label=f"Best epoch ({best_epoch})"
            )

        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.title(f"Training and Validation {title}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        output_path = output_dir / f"{filename.lower()}_curve.png"
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.show()
        plt.close()

        print(f"Saved: {output_path}")

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation Dice: {df.loc[best_idx, 'val_dice']:.4f}")
    print(f"Best validation IoU: {df.loc[best_idx, 'val_iou']:.4f}")


if __name__ == "__main__":
    main()