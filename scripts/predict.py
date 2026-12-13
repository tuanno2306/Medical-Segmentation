"""Predict a single image without a label and save a mask at original resolution."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from src.datasets.polyp_dataset import image_tensor
from src.utils.checkpoint import load_evaluation_model


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--legacy-config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions"))
    args = parser.parse_args()
    model, config, _ = load_evaluation_model(args.checkpoint, args.legacy_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    tensor = image_tensor(
        image, (config["image_size"],) * 2, config.get("rgb_mean"), config.get("rgb_std")
    )
    logits = model(tensor.unsqueeze(0).to(device))
    binary = logits[0, 0].sigmoid() >= config.get("threshold", 0.5)
    mask = Image.fromarray(binary.cpu().numpy()).resize(image.size, Image.Resampling.NEAREST)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mask.convert("L").save(args.output_dir / f"{args.image.stem}_mask.png")
    overlay = Image.blend(image, Image.new("RGB", image.size, "lime"), 0.35)
    Image.composite(overlay, image, mask).save(args.output_dir / f"{args.image.stem}_overlay.png")


if __name__ == "__main__":
    main()
