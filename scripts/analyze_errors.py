import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.models.unet import UNet
from src.datasets.build_dataloader import build_dataloaders


MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def denormalize(image):
    image = image.permute(1, 2, 0).cpu().numpy()
    return np.clip(image * STD + MEAN, 0, 1)


def calculate_dice(pred, target, eps=1e-7):
    pred = pred.flatten()
    target = target.flatten()

    intersection = (pred * target).sum()
    return (2 * intersection + eps) / (
        pred.sum() + target.sum() + eps
    )


def create_visualization(samples, title, output_path):
    fig, axes = plt.subplots(
        len(samples), 4,
        figsize=(16, 4 * len(samples))
    )

    if len(samples) == 1:
        axes = axes.reshape(1, 4)

    for row, sample in enumerate(samples):
        image = sample["image"]
        gt = sample["gt"]
        pred = sample["pred"]

        error_map = np.zeros((*gt.shape, 3), dtype=np.uint8)

        tp = (gt == 1) & (pred == 1)
        fp = (gt == 0) & (pred == 1)
        fn = (gt == 1) & (pred == 0)

        error_map[tp] = [0, 255, 0]
        error_map[fp] = [255, 0, 0]
        error_map[fn] = [0, 100, 255]

        overlay = (image * 255).astype(np.uint8)
        overlay = (
            0.55 * overlay + 0.45 * error_map
        ).clip(0, 255).astype(np.uint8)

        axes[row, 0].imshow(image)
        axes[row, 0].set_title("Original")

        axes[row, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title("Ground Truth")

        axes[row, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].set_title("Prediction")

        axes[row, 3].imshow(overlay)
        axes[row, 3].set_title(
            f"Error Map - Dice: {sample['dice']:.4f}"
        )

        for ax in axes[row]:
            ax.axis("off")

        axes[row, 0].set_ylabel(
            sample["name"],
            fontsize=9
        )

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    with open("configs/unet.yaml", "r", encoding="utf-8") as f:
        config = __import__("yaml").safe_load(f)

    with open("data/splits/kvasir_split.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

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
        "outputs/checkpoints/best_unet.pth",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results = []
    idx = 0

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=device.type == "cuda"
            ):
                logits = model(images)

            predictions = (
                torch.sigmoid(logits) > 0.5
            ).float()

            for i in range(images.size(0)):
                dice = calculate_dice(
                    predictions[i],
                    masks[i]
                ).item()

                results.append({
                    "name": Path(splits["test"][idx]).stem,
                    "dice": dice,
                    "image": denormalize(images[i].cpu()),
                    "gt": masks[i, 0].cpu().numpy(),
                    "pred": predictions[i, 0].cpu().numpy()
                })

                idx += 1

    results.sort(key=lambda x: x["dice"])

    output_dir = Path("outputs/error_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([
        {"image": x["name"], "dice": x["dice"]}
        for x in results
    ])

    df.to_csv(
        output_dir / "per_image_dice.csv",
        index=False
    )

    worst = results[:5]
    best = results[-5:][::-1]

    create_visualization(
        worst,
        "5 Worst Test Predictions",
        output_dir / "worst_cases.png"
    )

    create_visualization(
        best,
        "5 Best Test Predictions",
        output_dir / "best_cases.png"
    )

    print("\nWorst 5 predictions:")
    print(df.head(5).to_string(index=False))

    print("\nBest 5 predictions:")
    print(df.tail(5).iloc[::-1].to_string(index=False))

    print("\nSaved results to:", output_dir)


if __name__ == "__main__":
    main()
