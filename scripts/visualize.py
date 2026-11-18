from pathlib import Path

import torch
import yaml
import matplotlib.pyplot as plt
import numpy as np

from src.models.unet import UNet
from src.datasets.build_dataloader import build_dataloaders


MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def denormalize(image):
    image = image.permute(1, 2, 0).cpu().numpy()
    image = image * STD + MEAN
    return np.clip(image, 0, 1)


def main():
    with open("configs/unet.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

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

    images_list = []
    masks_list = []
    predictions_list = []

    with torch.no_grad():
        for images, masks in test_loader:
            images_gpu = images.to(device)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=device.type == "cuda"
            ):
                logits = model(images_gpu)

            predictions = (
                torch.sigmoid(logits) > 0.5
            ).float().cpu()

            images_list.extend(images.cpu())
            masks_list.extend(masks.cpu())
            predictions_list.extend(predictions)

            if len(images_list) >= 8:
                break

    num_samples = min(8, len(images_list))

    fig, axes = plt.subplots(
        num_samples, 4,
        figsize=(16, 4 * num_samples)
    )

    if num_samples == 1:
        axes = axes.reshape(1, 4)

    for i in range(num_samples):
        image = denormalize(images_list[i])
        gt = masks_list[i][0].numpy()
        pred = predictions_list[i][0].numpy()

        axes[i, 0].imshow(image)
        axes[i, 0].set_title("Original Image")

        axes[i, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("Ground Truth")

        axes[i, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[i, 2].set_title("Prediction")

        axes[i, 3].imshow(image)
        gt_overlay = np.ma.masked_where(gt == 0, gt)
        pred_overlay = np.ma.masked_where(pred == 0, pred)
        axes[i, 3].imshow(gt_overlay, cmap="Greens", alpha=0.5, vmin=0, vmax=1)
        axes[i, 3].imshow(pred_overlay, cmap="Reds", alpha=0.5, vmin=0, vmax=1)
        axes[i, 3].set_title("Overlay: GT (Green), Pred (Red)")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()

    output_dir = Path("outputs/predictions")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "test_visualization.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.show()

    print("Visualization saved to:", output_path)


if __name__ == "__main__":
    main()
