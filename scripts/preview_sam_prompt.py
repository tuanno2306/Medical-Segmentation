"""Preview a ground-truth box prompt on the first Kvasir-SEG validation image."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.datasets.splits import read_manifest
from src.models.sam_prompt import prompt_box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/Kvasir-SEG"))
    parser.add_argument("--split-file", type=Path, default=Path("data/splits/val.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sam-preview"))
    parser.add_argument("--clean-box", action="store_true")
    args = parser.parse_args()
    root = args.data_dir
    names = read_manifest(args.split_file)
    if not names:
        parser.error("Expected a nonempty split")
    filename = names[0]
    with Image.open(root / "images" / filename) as source:
        image = source.convert("RGB")
    with Image.open(root / "masks" / filename) as source:
        mask = np.asarray(source.convert("L")) >= 128
    if mask.shape != (image.height, image.width):
        raise ValueError("Image and mask dimensions differ")
    box = prompt_box(mask, args.clean_box)
    preview = Image.new("RGB", (2 * image.width, image.height + 24))
    preview.paste(image, (0, 24))
    preview.paste(Image.fromarray(mask).convert("RGB"), (image.width, 24))
    draw = ImageDraw.Draw(preview)
    x0, y0, x1, y1 = box
    draw.rectangle((x0, y0 + 24, x1, y1 + 24), outline="lime", width=3)
    draw.text((5, 4), "Image + GT box", fill="white")
    draw.text((image.width + 5, 4), "Ground truth", fill="white")
    output = args.output_dir / (Path(filename).stem + ".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    preview.save(output)
    print(f"{filename} | size={image.size} | box={box} | preview={output}")


if __name__ == "__main__":
    main()
