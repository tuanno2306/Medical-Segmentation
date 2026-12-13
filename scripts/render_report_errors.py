"""Render a report panel from saved binary predictions and ground truth."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def error_map(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Color true positives white, false positives red, and false negatives blue."""
    colors = np.zeros((*target.shape, 3), dtype=np.uint8)
    colors[prediction & target] = (255, 255, 255)
    colors[prediction & ~target] = (230, 48, 48)
    colors[~prediction & target] = (44, 110, 230)
    return colors


def read_score(run: Path, filename: str) -> dict:
    """Find the metrics row corresponding to the requested prediction."""
    with (run / "per_image_metrics.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["filename"] == filename:
                return row
    raise ValueError(f"{filename} is missing from {run}/per_image_metrics.csv")


def plot_row(axes, data: Path, filename: str, runs: list, show_mask: bool) -> None:
    """Draw the image, target, and saved predictions for one case."""
    first_mask = runs[0][1] / "masks" / f"{Path(filename).stem}.png"
    with Image.open(first_mask) as image:
        size = image.size
    with Image.open(data / "images" / filename) as image:
        axes[0].imshow(image.convert("RGB").resize(size, Image.Resampling.BILINEAR))
    with Image.open(data / "masks" / filename) as mask:
        target = np.asarray(mask.convert("L").resize(size, Image.Resampling.NEAREST)) >= 128
    axes[1].imshow(target, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("RGB")
    axes[1].set_title("Ground truth")
    offset = 2
    for label, run in runs:
        row = read_score(run, filename)
        with Image.open(run / "masks" / f"{Path(filename).stem}.png") as image:
            prediction = np.asarray(image.convert("L")) >= 128
        if prediction.shape != target.shape:
            raise ValueError(f"Mask size mismatch for {filename}: {run}")
        if show_mask:
            axes[offset].imshow(prediction, cmap="gray", vmin=0, vmax=1)
            axes[offset].set_title(f"{label} mask")
            offset += 1
        axes[offset].imshow(error_map(prediction, target))
        axes[offset].set_title(f"{label} | Dice {float(row['dice']):.3f}", fontsize=9)
        offset += 1
    for axis in axes:
        axis.axis("off")


def main() -> None:
    """Render selected cases from one or more evaluation runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--run", action="append", nargs=2, required=True, metavar=("LABEL", "DIR"))
    parser.add_argument("--show-mask", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = [(label, Path(path)) for label, path in args.run]
    cols = 2 + len(runs) * (2 if args.show_mask else 1)
    fig, axes = plt.subplots(
        len(args.case),
        cols,
        squeeze=False,
        figsize=(2.4 * cols, 2.5 * len(args.case)),
        layout="constrained",
    )
    for row, filename in zip(axes, args.case, strict=True):
        plot_row(row, args.data_dir, filename, runs, args.show_mask)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
