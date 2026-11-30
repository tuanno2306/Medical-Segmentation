import json
from pathlib import Path

import torch
import yaml
from torch.amp import autocast
from tqdm import tqdm

from src.models.unet import UNet
from src.datasets.build_dataloader import build_dataloaders
from src.engine.losses import CombinedLoss
from src.metrics.segmentation_metrics import SegmentationMetrics


def main():
    with open("configs/unet.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_dir = Path("outputs/runs/unet_full_metrics")
    checkpoint_path = output_dir / "checkpoints" / "best_unet.pth"

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, _, test_loader = build_dataloaders(
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"]
    )

    model = UNet(
        n_channels=config["model"]["in_channels"],
        n_classes=config["model"]["out_channels"],
        bilinear=config["model"]["bilinear"]
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    criterion = CombinedLoss(
        bce_weight=config["loss"]["bce_weight"],
        focal_weight=config["loss"]["focal_weight"],
        alpha=config["loss"]["alpha"],
        gamma=config["loss"]["gamma"]
    )

    use_amp = device.type == "cuda"

    total_loss = 0.0
    total_samples = 0
    metrics = SegmentationMetrics(threshold=0.5)

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Testing"):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with autocast(
                device_type=device.type,
                enabled=use_amp
            ):
                logits = model(images)
                loss = criterion(logits, masks)

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            metrics.update(logits, masks)

    results = metrics.compute()
    results["loss"] = total_loss / total_samples
    results["checkpoint_epoch"] = checkpoint["epoch"]

    print("\nTest Results")
    print("Checkpoint epoch:", checkpoint["epoch"])

    for name, value in results.items():
        if isinstance(value, (int, float)):
            print(f"{name}: {value:.4f}")

    result_path = output_dir / "test_results.json"

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(f"\nTest results saved to: {result_path}")


if __name__ == "__main__":
    main()