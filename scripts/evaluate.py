"""Evaluate a binary segmentation checkpoint on a saved split."""

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image

from src.datasets.external import ExternalPolypDataset
from src.datasets.polyp_dataset import PolypDataset
from src.datasets.splits import fingerprint, verify_split
from src.engine.evaluator import evaluate_dataset
from src.metrics.report_metrics import summarize
from src.utils.checkpoint import load_evaluation_model
from src.utils.visualization import save_examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--legacy-config",
        type=Path,
        help="Saved YAML config for a checkpoint without embedded config",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/Kvasir-SEG"))
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--external-images", type=Path)
    parser.add_argument("--external-masks", type=Path)
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--no-examples", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Default: <checkpoint directory>/evaluation/<checkpoint filename>/<split name>",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("batch size and CPU threads must be positive")

    if bool(args.external_images) != bool(args.external_masks):
        parser.error("Specify both external image and mask directories")
    if args.split_file is not None and args.external_images is not None:
        parser.error("Choose a split manifest or external directories")
    if args.split_file is None and args.external_images is None:
        args.split_file = Path("data/splits/test.txt")
    return args


def main() -> None:
    """Evaluate a checkpoint and export aggregate and per-image scores."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    try:
        model, config, checkpoint_metadata = load_evaluation_model(
            args.checkpoint, args.legacy_config
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    model.to(device)
    size = config["image_size"]
    if args.external_images is not None:
        dataset = ExternalPolypDataset(args.external_images, args.external_masks, config)
        split_label = "external"
        split_status = "external"
        split_source = {"images": str(args.external_images), "masks": str(args.external_masks)}
    else:
        dataset = PolypDataset(
            args.data_dir,
            args.split_file,
            (size, size),
            rgb_mean=config.get("rgb_mean"),
            rgb_std=config.get("rgb_std"),
        )
        split_status = verify_split(config, args.split_file, dataset.filenames)
        if split_status == "incompatible-tuan1":
            print("Diagnostic only: the original tuan1 train split overlaps the main test set.")
        if split_status == "unverified-legacy":
            print("Legacy checkpoint: verify training IDs before comparison.")
        split_label = args.split_file.stem
        split_source = str(args.split_file)
    threshold = config.get("threshold", 0.5)
    print(f"Evaluating {len(dataset)} images on {device} at {size}x{size}", flush=True)
    scores, predictions = evaluate_dataset(model, dataset, device, args.batch_size, threshold)

    summary = {
        "checkpoint": str(args.checkpoint),
        **checkpoint_metadata,
        "split": split_source,
        "split_status": split_status,
        "evaluated_ids_sha256": fingerprint(dataset.filenames),
        "aggregation": "macro",
        "training": {
            k: v
            for k, v in config.items()
            if k not in {"segformer_config", "data_dir", "output_dir", "split_dir", "config"}
            and not k.startswith("wandb")
        },
        "image_size": size,
        "threshold": threshold,
        "count": len(scores),
        **summarize(scores),
        "mean_bce": sum(row["bce"] for row in scores) / len(scores),
    }
    output_dir = args.output_dir or (
        args.checkpoint.parent / "evaluation" / args.checkpoint.name / split_label
    )
    export_results(output_dir, summary, scores)
    if args.save_masks:
        masks_dir = output_dir / "masks"
        masks_dir.mkdir(exist_ok=True)
        for row, prediction in zip(scores, predictions, strict=True):
            Image.fromarray(prediction.astype("uint8") * 255).save(
                masks_dir / f"{Path(row['filename']).stem}.png"
            )
    if not args.no_examples:
        save_examples(dataset, predictions, scores, output_dir / "examples.png")
    print(f"Results saved to {output_dir}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "training"}, indent=2), flush=True)


def export_results(output_dir: Path, summary: dict, scores: list[dict]) -> None:
    """Write the evaluation JSON and per-image CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps({**summary, "per_image": scores}, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "per_image_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)


if __name__ == "__main__":
    main()
