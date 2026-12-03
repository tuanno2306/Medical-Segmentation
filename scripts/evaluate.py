"""Evaluate a binary segmentation checkpoint on a saved split."""

import argparse
import json
from pathlib import Path

import torch

from src.datasets.polyp_dataset import PolypDataset
from src.engine.evaluator import evaluate_dataset
from src.utils.checkpoint import load_evaluation_model
from src.utils.visualization import save_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--legacy-config", type=Path,
                        help="Saved YAML config for a hiu checkpoint without embedded config")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/Kvasir-SEG"))
    parser.add_argument("--split-file", type=Path, default=Path("data/splits/test.txt"))
    parser.add_argument("--output-dir", type=Path, help="Default: <checkpoint directory>/evaluation/<checkpoint filename>/<split name>")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("batch size and CPU threads must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    try:
        model, config, checkpoint_metadata = load_evaluation_model(args.checkpoint, args.legacy_config)
    except ValueError as exc:
        parser.error(str(exc))
    model.to(device)
    size = config["image_size"]
    dataset = PolypDataset(args.data_dir, args.split_file, (size, size),
                           rgb_mean=config.get("rgb_mean"), rgb_std=config.get("rgb_std"))
    threshold = config.get("threshold", 0.5)
    print(f"Evaluating {len(dataset)} images on {device} at {size}x{size}", flush=True)
    scores, predictions = evaluate_dataset(model, dataset, device, args.batch_size, threshold)

    summary = {
        "checkpoint": str(args.checkpoint),
        **checkpoint_metadata,
        "split": str(args.split_file),
        "image_size": size,
        "threshold": threshold,
        "count": len(scores),
        "mean_dice": sum(item["dice"] for item in scores) / len(scores),
        "mean_iou": sum(item["iou"] for item in scores) / len(scores),
    }
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = args.checkpoint.parent / "evaluation" / args.checkpoint.name / args.split_file.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps({**summary, "per_image": scores}, indent=2) + "\n",
        encoding="utf-8",
    )
    save_examples(dataset, predictions, scores, output_dir / "examples.png")
    print(f"Results saved to {output_dir}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
