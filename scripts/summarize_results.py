"""Build the architecture comparison from evaluations on the fixed main test set."""

import argparse
import csv
import json
from pathlib import Path

import yaml

from src.datasets.splits import MAIN_SPLITS, fingerprint
from src.metrics.report_metrics import summarize

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MODELS = ("scratch", "resnet34", "resnet50", "efficientnet-b0", "transunet", "segformer-b4")


def comparison_row(result: dict, allow_legacy: bool = False) -> dict:
    """Reject incompatible runs and recompute per-image means for Table 1."""
    config = result["training"]
    encoder = config["encoder"]
    status = result["split_status"]
    if encoder not in MODELS or result.get("aggregation") != "macro":
        raise ValueError("Expected a main architecture evaluation")
    rows = result["per_image"]
    if fingerprint([row["filename"] for row in rows]) != MAIN_SPLITS["test"]:
        raise ValueError("Expected the 100 main test IDs")
    expected = yaml.safe_load((CONFIGS / "comparison.yaml").read_text(encoding="utf-8"))
    if encoder == "transunet":
        expected.update(
            yaml.safe_load((CONFIGS / "transunet_bce.yaml").read_text(encoding="utf-8"))
        )
    if status == "verified" and config.get("split_sha256") == MAIN_SPLITS:
        expected["pretrained"] = encoder != "scratch"
    elif (
        allow_legacy and status == "unverified-legacy" and encoder in ("scratch", "efficientnet-b0")
    ):
        # Only these two historical main runs predate the checkpoint split metadata.
        for key in (
            "optimizer",
            "scheduler",
            "augmentation",
            "early_stopping_patience",
            "dropout",
            "warmup_epochs",
        ):
            if key not in config:
                expected.pop(key)
    else:
        raise ValueError(f"Unverified or incompatible training split for {encoder}")
    for key in ("encoder", "data_dir", "split_dir", "workers", "wandb_entity", "wandb_project"):
        expected.pop(key, None)
    if encoder == "resnet34" and not config.get("bilinear", True):
        raise ValueError("The ResNet34 comparison uses bilinear upsampling")
    different = [k for k, v in expected.items() if result.get(k, config.get(k)) != v]
    if (
        different
        or config.get("encoder_lr")
        or config.get("decoder_lr")
        or config.get("freeze_encoder")
    ):
        raise ValueError(f"Non-comparison settings for {encoder}: {different}")
    scores = summarize(rows)
    return {
        "encoder": encoder,
        "split_status": status,
        "epoch": result["checkpoint_epoch"],
        **{
            key: scores["mean_" + key] for key in ("dice", "iou", "recall", "precision", "accuracy")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("outputs/architecture_comparison.csv"))
    parser.add_argument(
        "--allow-legacy-baselines",
        action="store_true",
        help="Include manually checked scratch/B0 runs with missing split metadata",
    )
    args = parser.parse_args()
    rows = {}
    for path in args.metrics:
        try:
            row = comparison_row(
                json.loads(path.read_text(encoding="utf-8")), args.allow_legacy_baselines
            )
        except (KeyError, ValueError) as exc:
            parser.error(f"{path}: {exc}")
        if row["encoder"] in rows:
            parser.error(f"Duplicate model: {row['encoder']}")
        rows[row["encoder"]] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[model] for model in MODELS if model in rows)
    print(f"Saved {len(rows)}/{len(MODELS)} models to {args.output}")


if __name__ == "__main__":
    main()
