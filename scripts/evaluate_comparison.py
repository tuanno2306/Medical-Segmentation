import json
from pathlib import Path
import argparse
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

from src.datasets.build_comparison_dataloader import (
    build_comparison_dataloaders
)
from src.engine.comparison_metrics import batch_segmentation_metrics
from src.models.build_model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/resnet50_bce.yaml"
    )
    args = parser.parse_args()

    config_path = args.config

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, _, test_loader = build_comparison_dataloaders(
        data_dir=config["data_dir"],
        split_path=config["split_path"],
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        num_workers=config["workers"]
    )

    model_kwargs = {}

    if config["encoder"] == "transunet":
        model_kwargs = {
            "embed_dim": config.get("embed_dim", 384),
            "num_heads": config.get("num_heads", 6),
            "num_layers": config.get("num_layers", 6),
            "mlp_dim": config.get("mlp_dim", 1536),
            "dropout": config.get("dropout", 0.1)
        }

    model = build_model(
        encoder_id=config["encoder"],
        pretrained=False,
        **model_kwargs
    ).to(device)

    output_dir = Path(config["output_dir"])
    checkpoint = torch.load(
        output_dir / "best.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    criterion = nn.BCEWithLogitsLoss()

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

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            loss = criterion(logits, masks)

            metrics = batch_segmentation_metrics(
                logits,
                masks,
                threshold=config["threshold"]
            )

            batch_size = images.size(0)

            totals["loss"] += loss.item() * batch_size

            for key in ("dice", "iou", "precision", "recall"):
                totals[key] += metrics[key].sum().item()

            for key in ("tp", "fp", "fn", "tn"):
                totals[key] += metrics[key].sum().item()

            total_samples += batch_size

    results = {
        "checkpoint_epoch": checkpoint["epoch"],
        "num_test_samples": total_samples
    }

    for key in ("loss", "dice", "iou", "precision", "recall"):
        results[f"test_{key}"] = totals[key] / total_samples

    for key in ("tp", "fp", "fn", "tn"):
        results[f"test_{key}"] = totals[key]

    print("\nTest Results")
    for key, value in results.items():
        print(f"{key}: {value}")

    with open(
        output_dir / "test_results.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved: {output_dir / 'test_results.json'}")


if __name__ == "__main__":
    main()