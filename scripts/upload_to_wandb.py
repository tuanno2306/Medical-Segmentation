
import json
from pathlib import Path

import pandas as pd
import wandb


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "outputs" / "runs" / "unet_full_metrics"

HISTORY_PATH = RUN_DIR / "logs" / "history.csv"
TEST_PATH = RUN_DIR / "test_results.json"
PLOTS_DIR = RUN_DIR / "plots"
CHECKPOINT_PATH = RUN_DIR / "checkpoints" / "best_unet.pth"

df = pd.read_csv(HISTORY_PATH)

required_columns = [
    "epoch",
    "train_loss", "train_dice", "train_iou",
    "train_precision", "train_recall",
    "val_loss", "val_dice", "val_iou",
    "val_precision", "val_recall",
    "learning_rate",
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"history.csv thiếu các cột: {missing}")

if "best_val_dice" not in df.columns:
    df["best_val_dice"] = df["val_dice"].cummax()

if "best_val_iou" not in df.columns:
    df["best_val_iou"] = df["val_iou"].cummax()

with open(TEST_PATH, "r", encoding="utf-8") as f:
    test_results = json.load(f)

best_dice_row = df.loc[df["val_dice"].idxmax()]
best_iou_row = df.loc[df["val_iou"].idxmax()]

run = wandb.init(
    project="BTL_DL_2026",
    name="unet-bce-focal-full-metrics",
    job_type="retrospective-logging",
    notes="Upload kết quả training 100 epochs và test metrics, không train lại.",
    config={
        "model": "U-Net",
        "dataset": "Kvasir-SEG",
        "image_size": 352,
        "input_channels": 3,
        "batch_size": 2,
        "epochs_completed": len(df),
        "optimizer": "Adam",
        "learning_rate": 5e-5,
        "weight_decay": 1e-4,
        "scheduler": "ReduceLROnPlateau",
        "scheduler_mode": "max",
        "scheduler_factor": 0.5,
        "scheduler_patience": 5,
        "min_learning_rate": 1e-6,
        "early_stopping_patience": 15,
        "loss": "0.5 BCE + 0.5 Focal",
        "focal_alpha": 0.75,
        "focal_gamma": 2.0,
        "train_val_test_split": "800/100/100",
        "seed": 42,
        "amp": True,
    },
)

for _, row in df.iterrows():
    metrics = {
        "epoch": int(row["epoch"]),
        "train/loss": float(row["train_loss"]),
        "train/dice": float(row["train_dice"]),
        "train/iou": float(row["train_iou"]),
        "train/precision": float(row["train_precision"]),
        "train/recall": float(row["train_recall"]),
        "val/loss": float(row["val_loss"]),
        "val/dice": float(row["val_dice"]),
        "val/iou": float(row["val_iou"]),
        "val/precision": float(row["val_precision"]),
        "val/recall": float(row["val_recall"]),
        "best_val/dice": float(row["best_val_dice"]),
        "best_val/iou": float(row["best_val_iou"]),
        "learning_rate": float(row["learning_rate"]),
    }

    run.log(metrics, step=int(row["epoch"]))

summary_metrics = {
    "best_dice_epoch": int(best_dice_row["epoch"]),
    "best_val_dice": float(best_dice_row["val_dice"]),
    "best_iou_epoch": int(best_iou_row["epoch"]),
    "best_val_iou": float(best_iou_row["val_iou"]),
    "test/loss": float(test_results["loss"]),
    "test/dice": float(test_results["dice"]),
    "test/iou": float(test_results["iou"]),
    "test/precision": float(test_results["precision"]),
    "test/recall": float(test_results["recall"]),
}

run.summary.update(summary_metrics)

for plot_path in sorted(PLOTS_DIR.glob("*.png")):
    run.log({
        f"plots/{plot_path.stem}": wandb.Image(str(plot_path))
    })

artifact = wandb.Artifact(
    name="unet-full-metrics-results",
    type="training-results",
)

artifact.add_file(str(HISTORY_PATH))
artifact.add_file(str(TEST_PATH))

for plot_path in PLOTS_DIR.glob("*.png"):
    artifact.add_file(str(plot_path))

if CHECKPOINT_PATH.exists():
    artifact.add_file(str(CHECKPOINT_PATH))

run.log_artifact(artifact)

print("Run ID:", run.id)
print("Summary:", dict(run.summary))

run.finish()

print("W&B upload completed.")
