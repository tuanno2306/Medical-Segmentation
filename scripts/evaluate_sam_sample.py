"""Run SAM ViT-B with a ground-truth box on a validation subset."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.datasets.splits import read_manifest
from src.metrics.report_metrics import counts, scores_from_counts, summarize
from src.models.sam_prompt import prompt_box


def evaluate_image(predictor, filename, output, root, clean=False):
    with Image.open(root / "images" / filename) as source:
        image = source.convert("RGB")
    with Image.open(root / "masks" / filename) as source:
        target = np.asarray(source.convert("L")) >= 128
    if target.shape != (image.height, image.width):
        raise ValueError("Image and mask dimensions differ")
    box = prompt_box(target, clean)

    with torch.inference_mode():
        predictor.set_image(np.array(image))
        masks, _, _ = predictor.predict(box=np.asarray(box), multimask_output=False)
    prediction = masks[0]
    size = (256, 256)
    pred_small, gt_small = (
        np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
        for mask in (prediction, target)
    )
    confusion = counts(pred_small, gt_small)
    metrics = {
        "filename": filename,
        "prompt": "ground-truth box",
        "box_xyxy": box,
        "original_size_wh": image.size,
        "scoring_size_wh": size,
        **confusion,
        **scores_from_counts(confusion),
    }
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prediction).save(output / "prediction.png")
    ImageDraw.Draw(image).rectangle(box, outline="lime", width=3)
    panel = Image.new("RGB", (image.width * 3, image.height + 24))
    labels = ("Image + GT box", "Ground truth", "SAM prediction")
    for i, tile in enumerate((image, Image.fromarray(target), Image.fromarray(prediction))):
        x = i * image.width
        panel.paste(tile.convert("RGB"), (x, 24))
        ImageDraw.Draw(panel).text((x + 5, 4), labels[i], fill="white")
    panel.save(output / "comparison.png")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/Kvasir-SEG"))
    parser.add_argument("--split-file", type=Path, default=Path("data/splits/val.txt"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/checkpoints/sam_vit_b_01ec64.pth")
    )
    parser.add_argument(
        "--limit", type=int, help="Evaluate the first N validation images (default: all)."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--clean-box",
        action="store_true",
        help="Exclude isolated one-pixel components when constructing the box.",
    )
    args = parser.parse_args()
    filenames = read_manifest(args.split_file)
    if not filenames or (args.limit is not None and not 1 <= args.limit <= len(filenames)):
        parser.error("Expected a nonempty split and a limit within its size")
    filenames = filenames[: args.limit]
    if args.output_dir is None:
        mode = "clean-box" if args.clean_box else "gtbox"
        args.output_dir = (
            Path("outputs") / f"sam-vit-b-{mode}-{args.split_file.stem}{len(filenames)}"
        )
    from segment_anything import SamPredictor, sam_model_registry

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = sam_model_registry["vit_b"](checkpoint=str(args.checkpoint)).to(device).eval()
    predictor = SamPredictor(model)
    results = []
    for filename in filenames:
        row = evaluate_image(
            predictor,
            filename,
            args.output_dir / Path(filename).stem,
            args.data_dir,
            args.clean_box,
        )
        results.append(row)
        print(f"{filename}: Dice={row['dice']:.4f}, IoU={row['iou']:.4f}", flush=True)
    summary = {
        "clean_box": args.clean_box,
        "count": len(results),
        "split": args.split_file.stem,
        "prompt": "ground-truth box",
        "aggregation": "macro",
        **summarize(results),
        "per_image": results,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
