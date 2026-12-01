import csv
import json
from pathlib import Path
import argparse
import wandb
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/resnet50_bce.yaml"
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_dir = Path(config["output_dir"])

    with open(output_dir / "history.csv", "r", newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))

    with open(output_dir / "test_results.json", "r", encoding="utf-8") as f:
        test_results = json.load(f)

    run = wandb.init(
        entity=config["wandb_entity"],
        project=config["wandb_project"],
        name=config.get("wandb_run_name", "unet-resnet50-bce"),
        config=config
    )

    with open(output_dir / "wandb_run_id.txt", "w", encoding="utf-8") as f:
        f.write(run.id)

    run.define_metric("epoch")
    run.define_metric("train/*", step_metric="epoch")
    run.define_metric("val/*", step_metric="epoch")
    run.define_metric("system/*", step_metric="epoch")
    run.define_metric("optimizer/*", step_metric="epoch")

    metric_names = (
        "loss", "dice", "iou",
        "precision", "recall",
        "tp", "fp", "fn", "tn"
    )

    for row in history:
        epoch = int(row["epoch"])
        metrics = {"epoch": epoch}

        for split in ("train", "val"):
            for metric in metric_names:
                metrics[f"{split}/{metric}"] = float(
                    row[f"{split}_{metric}"]
                )

        metrics["optimizer/learning_rate"] = float(row["learning_rate"])
        metrics["system/epoch_time"] = float(row["epoch_time"])
        metrics["system/peak_gpu_memory_gb"] = float(
            row["peak_gpu_memory_gb"]
        )

        run.log(metrics)

    test_metrics = {
        "test/checkpoint_epoch": test_results["checkpoint_epoch"],
        "test/loss": test_results["test_loss"],
        "test/dice": test_results["test_dice"],
        "test/iou": test_results["test_iou"],
        "test/precision": test_results["test_precision"],
        "test/recall": test_results["test_recall"],
        "test/tp": test_results["test_tp"],
        "test/fp": test_results["test_fp"],
        "test/fn": test_results["test_fn"],
        "test/tn": test_results["test_tn"]
    }

    run.log(test_metrics)

    print("\nW&B upload completed!")
    print("Run name:", run.name)
    print("Run ID:", run.id)
    print("Run URL:", run.url)

    run.finish()


if __name__ == "__main__":
    main()
