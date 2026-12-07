"""Evaluate a trained segmentation checkpoint on internal and/or external test sets.

Supports:
  - ``--eval-split external`` (default): evaluate on an external dataset
    (local folders or HuggingFace Hub repo such as ``berkaytrhn/cvc-clinicdb``).
  - ``--eval-split internal_test``: evaluate on the held-out internal test split
    defined by the YAML config (e.g. 100 Kvasir-SEG test images with seed=42).
  - ``--eval-split both``: evaluate on both internal and external test sets in
    one command and print/save a side-by-side comparison summary.

Computes both dataset-level (micro) metrics matching ``Evaluator`` and
per-image (macro, mean +/- std) metrics standard for polyp benchmarks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from dotenv import load_dotenv
from PIL import Image
from torch.utils.data import DataLoader

from src.datasets.polyp_dataset import PolypDataset
from src.datasets.split_dataset import VALID_EXTENSIONS, split_image_mask_pairs
from src.datasets.transform import IMAGENET_MEAN, IMAGENET_STD, SegmentationTransform
from src.engine.losses import build_loss
from src.metrics.segmentation_metrics import compute_confusion_counts, metrics_from_counts
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.logger import WandbLogger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a segmentation checkpoint on internal and/or external test sets"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gs1-elr6e5-dlr6e5.yaml",
        help="Path to YAML model/training configuration file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/best_model/best_model.pth",
        help="Path to trained model checkpoint (.pth)",
    )
    parser.add_argument("--backbone", type=str, default=None, help="Override model backbone")
    parser.add_argument(
        "--eval-split",
        "--eval_split",
        dest="eval_split",
        type=str,
        choices=["external", "internal_test", "both"],
        default="external",
        help="Which test set(s) to evaluate: external, internal_test, or both",
    )
    parser.add_argument(
        "--split-seed",
        "--split_seed",
        dest="split_seed",
        type=int,
        default=None,
        help="Override split seed for internal_test split (defaults to config split_seed/seed)",
    )

    # External dataset source: either local directories OR HuggingFace dataset repo
    parser.add_argument("--images-dir", "--images_dir", dest="images_dir", type=str, default=None, help="Local directory containing external test images")
    parser.add_argument("--masks-dir", "--masks_dir", dest="masks_dir", type=str, default=None, help="Local directory containing external test ground-truth masks")
    parser.add_argument(
        "--hf-dataset",
        "--hf_dataset",
        dest="hf_dataset",
        type=str,
        default="berkaytrhn/cvc-clinicdb",
        help="HuggingFace dataset repo ID (used when --images-dir/--masks-dir are not set)",
    )
    parser.add_argument(
        "--hf-subdir",
        "--hf_subdir",
        dest="hf_subdir",
        type=str,
        default="CVC-ClinicDB",
        help="Subdirectory inside the HuggingFace dataset repo",
    )
    parser.add_argument(
        "--images-subdir",
        "--images_subdir",
        dest="images_subdir",
        type=str,
        default="Original",
        help="Images folder name inside --hf-subdir",
    )
    parser.add_argument(
        "--masks-subdir",
        "--masks_subdir",
        dest="masks_subdir",
        type=str,
        default="Ground Truth",
        help="Masks folder name inside --hf-subdir",
    )
    parser.add_argument(
        "--download-dir",
        "--download_dir",
        dest="download_dir",
        type=str,
        default="data/external/cvc_clinicdb",
        help="Local cache directory for downloaded HuggingFace dataset",
    )

    # Evaluation settings
    parser.add_argument("--image-size", "--image_size", dest="image_size", type=int, default=None, help="Override evaluation image size")
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=8, help="Evaluation batch size")
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=0, help="DataLoader num_workers")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for binary mask prediction")
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default="outputs/eval_cvc_clinicdb", help="Directory to save metrics JSON, CSV, and sample visuals")
    parser.add_argument("--save-samples", "--save_samples", dest="save_samples", type=int, default=6, help="Number of best/worst prediction comparison strips to save per split (0 to disable)")
    parser.add_argument("--max-samples", "--max_samples", dest="max_samples", type=int, default=None, help="Optional cap on number of test pairs (for quick smoke tests)")

    # Optional W&B logging
    parser.add_argument("--wandb", action="store_true", help="Log test metrics to Weights & Biases")
    parser.add_argument("--run-name", "--run_name", dest="run_name", type=str, default="eval-best-model", help="W&B run name when --wandb is enabled")
    parser.add_argument("--tags", nargs="+", default=["evaluation", "cvc-clinicdb"], help="W&B tags when --wandb is enabled")
    return parser.parse_args(argv)


def collect_image_mask_pairs(
    images_dir: str | Path,
    masks_dir: str | Path,
) -> list[tuple[Path, Path]]:
    """Match all image and mask files by filename stem in deterministic order."""
    img_root = Path(images_dir)
    mask_root = Path(masks_dir)

    if not img_root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {img_root}")
    if not mask_root.is_dir():
        raise FileNotFoundError(f"Masks directory not found: {mask_root}")

    mask_by_stem = {
        p.stem: p
        for p in sorted(mask_root.iterdir())
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    }

    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(img_root.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTENSIONS:
            continue
        mask_path = mask_by_stem.get(img_path.stem)
        if mask_path is not None:
            pairs.append((img_path, mask_path))

    if not pairs:
        raise FileNotFoundError(
            f"No matching image/mask pairs found in {img_root} and {mask_root}"
        )
    return pairs


def resolve_external_dataset_dirs(
    images_dir: str | Path | None = None,
    masks_dir: str | Path | None = None,
    hf_dataset: str = "berkaytrhn/cvc-clinicdb",
    hf_subdir: str = "CVC-ClinicDB",
    images_subdir: str = "Original",
    masks_subdir: str = "Ground Truth",
    download_dir: str | Path = "data/external/cvc_clinicdb",
) -> tuple[Path, Path]:
    """Return (images_dir, masks_dir) for an external dataset, downloading from HF if needed."""
    if images_dir is not None and masks_dir is not None:
        return Path(images_dir), Path(masks_dir)

    if images_dir is not None or masks_dir is not None:
        raise ValueError("Provide both images_dir and masks_dir, or neither.")

    local_root = Path(download_dir)
    base_dir = local_root / hf_subdir if hf_subdir else local_root
    resolved_images = base_dir / images_subdir
    resolved_masks = base_dir / masks_subdir

    if not (
        resolved_images.is_dir()
        and resolved_masks.is_dir()
        and any(resolved_images.iterdir())
    ):
        from huggingface_hub import snapshot_download

        allow_patterns = f"{hf_subdir}/*" if hf_subdir else None
        print(
            f"Downloading HuggingFace dataset '{hf_dataset}' "
            f"(subdir='{hf_subdir}') -> {local_root} ..."
        )
        snapshot_download(
            repo_id=hf_dataset,
            repo_type="dataset",
            local_dir=str(local_root),
            allow_patterns=allow_patterns,
        )

    return resolved_images, resolved_masks


def resolve_dataset_dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    """Return (images_dir, masks_dir) for the external dataset, downloading if needed."""
    return resolve_external_dataset_dirs(
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        hf_dataset=args.hf_dataset,
        hf_subdir=args.hf_subdir,
        images_subdir=args.images_subdir,
        masks_subdir=args.masks_subdir,
        download_dir=args.download_dir,
    )


def resolve_internal_test_pairs(
    cfg: dict[str, Any], split_seed: int | None = None
) -> list[tuple[Path, Path]]:
    """Return the deterministic internal test split defined by the config."""
    data_cfg = cfg["data"]
    seed = (
        split_seed
        if split_seed is not None
        else int(data_cfg.get("split_seed", data_cfg["seed"]))
    )
    splits = split_image_mask_pairs(
        images_dir=data_cfg["images_dir"],
        masks_dir=data_cfg["masks_dir"],
        train_ratio=data_cfg["train_ratio"],
        val_ratio=data_cfg["val_ratio"],
        test_ratio=data_cfg["test_ratio"],
        seed=seed,
    )
    return splits["test"]


def _denormalize_to_uint8(img_tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN, dtype=img_tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=img_tensor.dtype).view(3, 1, 1)
    img = (img_tensor.cpu() * std + mean).clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)


def _save_comparison_strip(
    image_tensor: torch.Tensor,
    mask_tensor: torch.Tensor,
    prob_tensor: torch.Tensor,
    threshold: float,
    save_path: Path,
) -> None:
    """Save a 4-panel PNG strip: [Original | GT Mask | Pred Mask | Error Overlay].

    Overlay color key: Green = TP, Red = FP, Blue = FN.
    """
    orig = _denormalize_to_uint8(image_tensor)
    gt = mask_tensor.squeeze(0).cpu().numpy() >= 0.5
    pred = prob_tensor.squeeze(0).cpu().numpy() >= threshold

    gt_rgb = np.repeat((gt.astype(np.uint8) * 255)[..., None], 3, axis=-1)
    pred_rgb = np.repeat((pred.astype(np.uint8) * 255)[..., None], 3, axis=-1)

    overlay = orig.astype(np.float32).copy()
    tp = gt & pred
    fp = (~gt) & pred
    fn = gt & (~pred)
    alpha = 0.45
    overlay[tp] = (1 - alpha) * overlay[tp] + alpha * np.array([0, 255, 0])
    overlay[fp] = (1 - alpha) * overlay[fp] + alpha * np.array([255, 0, 0])
    overlay[fn] = (1 - alpha) * overlay[fn] + alpha * np.array([0, 128, 255])
    overlay_rgb = np.clip(overlay, 0, 255).astype(np.uint8)

    strip = np.concatenate([orig, gt_rgb, pred_rgb, overlay_rgb], axis=1)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(save_path)


def _mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


@torch.no_grad()
def evaluate_external_dataset(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    pairs: list[tuple[Path, Path]],
    image_size: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    threshold: float = 0.5,
    save_samples: int = 0,
    samples_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run evaluation over all pairs and return (summary_metrics, per_image_rows)."""
    dataset = PolypDataset(
        pairs,
        transform=SegmentationTransform(image_size=image_size, is_train=False),
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    model.eval()
    total_loss = 0.0
    total_samples = 0
    total_tp = total_fp = total_fn = total_tn = 0.0
    per_image_rows: list[dict[str, Any]] = []
    cached_for_vis: list[tuple[float, str, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    sample_idx = 0
    total_batches = len(loader)
    for batch_num, (images, masks) in enumerate(loader, start=1):
        images_dev = images.to(device)
        masks_dev = masks.to(device)

        logits = model(images_dev)
        batch_loss = float(criterion(logits, masks_dev).item())
        probs = torch.sigmoid(logits)

        bs = images.shape[0]
        total_loss += batch_loss * bs
        total_samples += bs

        b_tp, b_fp, b_fn, b_tn = compute_confusion_counts(
            logits, masks_dev, threshold=threshold
        )
        total_tp += b_tp
        total_fp += b_fp
        total_fn += b_fn
        total_tn += b_tn

        for i in range(bs):
            img_path, _ = pairs[sample_idx]
            sample_idx += 1

            s_logit = logits[i : i + 1]
            s_mask = masks_dev[i : i + 1]
            s_loss = float(criterion(s_logit, s_mask).item())
            s_tp, s_fp, s_fn, s_tn = compute_confusion_counts(
                s_logit, s_mask, threshold=threshold
            )
            s_metrics = metrics_from_counts(s_tp, s_fp, s_fn, s_tn)
            per_image_rows.append(
                {
                    "image": img_path.name,
                    "dice": s_metrics["dice"],
                    "iou": s_metrics["iou"],
                    "precision": s_metrics["precision"],
                    "recall": s_metrics["recall"],
                    "accuracy": s_metrics["accuracy"],
                    "loss": s_loss,
                }
            )
            if save_samples > 0 and samples_dir is not None:
                cached_for_vis.append(
                    (
                        s_metrics["dice"],
                        img_path.stem,
                        images[i].cpu(),
                        masks[i].cpu(),
                        probs[i].cpu(),
                    )
                )

        if batch_num % 10 == 0 or batch_num == total_batches:
            print(f"Evaluated {sample_idx}/{len(pairs)} images...")

    micro_metrics = metrics_from_counts(total_tp, total_fp, total_fn, total_tn)
    micro_metrics["loss"] = total_loss / max(total_samples, 1)

    macro_metrics: dict[str, float] = {}
    for key in ("dice", "iou", "precision", "recall", "accuracy", "loss"):
        vals = [row[key] for row in per_image_rows]
        mean_v, std_v = _mean_std(vals)
        macro_metrics[f"{key}_mean"] = mean_v
        macro_metrics[f"{key}_std"] = std_v

    if save_samples > 0 and samples_dir is not None and cached_for_vis:
        cached_for_vis.sort(key=lambda item: item[0])
        k = min(save_samples, len(cached_for_vis))
        n_worst = k // 2
        n_best = k - n_worst
        selected = [
            ("worst", rank + 1, item) for rank, item in enumerate(cached_for_vis[:n_worst])
        ] + [
            ("best", rank + 1, item)
            for rank, item in enumerate(reversed(cached_for_vis[-n_best:]))
        ]
        for label, rank, (dice_val, stem, img_t, mask_t, prob_t) in selected:
            out_file = samples_dir / f"{label}_{rank:02d}_{stem}_dice{dice_val:.3f}.png"
            _save_comparison_strip(img_t, mask_t, prob_t, threshold, out_file)

    summary = {
        "num_images": len(pairs),
        "image_size": image_size,
        "threshold": threshold,
        "dataset_level": micro_metrics,
        "per_image": macro_metrics,
    }
    return summary, per_image_rows


def _save_split_outputs(
    split_label: str,
    summary: dict[str, Any],
    per_image_rows: list[dict[str, Any]],
    out_dir: Path,
    samples_dir: Path | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    csv_path = out_dir / "per_image_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image", "dice", "iou", "precision", "recall", "accuracy", "loss"]
        )
        writer.writeheader()
        writer.writerows(per_image_rows)

    dl = summary["dataset_level"]
    pi = summary["per_image"]
    print(f"\n=== {split_label} — Dataset-level (Micro) ===")
    print(
        f"Dice={dl['dice']:.4f} | IoU={dl['iou']:.4f} | "
        f"Precision={dl['precision']:.4f} | Recall={dl['recall']:.4f} | "
        f"Acc={dl['accuracy']:.4f} | Loss={dl['loss']:.4f}"
    )
    print(f"=== {split_label} — Per-image (Macro mean ± std) ===")
    print(
        f"Dice={pi['dice_mean']:.4f} ± {pi['dice_std']:.4f} | "
        f"IoU={pi['iou_mean']:.4f} ± {pi['iou_std']:.4f} | "
        f"Precision={pi['precision_mean']:.4f} ± {pi['precision_std']:.4f} | "
        f"Recall={pi['recall_mean']:.4f} ± {pi['recall_std']:.4f}"
    )
    print(f"Saved JSON -> {metrics_path}")
    print(f"Saved CSV  -> {csv_path}")
    if samples_dir is not None:
        print(f"Saved visuals -> {samples_dir}")


def main() -> None:
    load_dotenv()
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = dict(cfg["model"])
    if args.backbone is not None:
        model_cfg["backbone"] = args.backbone
    # Avoid downloading ImageNet backbone weights when loading a full trained checkpoint
    model_cfg["pretrained"] = False

    image_size = (
        args.image_size if args.image_size is not None else int(cfg["data"]["image_size"])
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")

    model = build_model(model_cfg).to(device)
    ckpt_meta = load_checkpoint(args.checkpoint, model, map_location=device)
    print(
        f"Loaded checkpoint (epoch={ckpt_meta.get('epoch')}, "
        f"best_val_score={ckpt_meta.get('best_score')})"
    )

    train_cfg = cfg["training"]
    criterion = build_loss(
        loss_name=train_cfg.get("loss", "bce"),
        bce_weight=train_cfg.get("bce_weight", 0.5),
        dice_weight=train_cfg.get("dice_weight", 0.5),
        focal_alpha=train_cfg.get("focal_alpha", 0.25),
        focal_gamma=train_cfg.get("focal_gamma", 2.0),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    targets: list[tuple[str, str, list[tuple[Path, Path]], dict[str, str]]] = []
    if args.eval_split in ("internal_test", "both"):
        internal_pairs = resolve_internal_test_pairs(cfg, split_seed=args.split_seed)
        if args.max_samples is not None:
            internal_pairs = internal_pairs[: args.max_samples]
        targets.append(
            (
                "internal_test",
                "Internal Test (Kvasir-SEG)",
                internal_pairs,
                {
                    "images_dir": str(cfg["data"]["images_dir"]),
                    "masks_dir": str(cfg["data"]["masks_dir"]),
                },
            )
        )

    if args.eval_split in ("external", "both"):
        ext_images_dir, ext_masks_dir = resolve_dataset_dirs(args)
        ext_pairs = collect_image_mask_pairs(ext_images_dir, ext_masks_dir)
        if args.max_samples is not None:
            ext_pairs = ext_pairs[: args.max_samples]
        targets.append(
            (
                "external_test",
                f"External Test ({args.hf_dataset if args.images_dir is None else ext_images_dir.name})",
                ext_pairs,
                {
                    "images_dir": str(ext_images_dir),
                    "masks_dir": str(ext_masks_dir),
                },
            )
        )

    all_summaries: dict[str, dict[str, Any]] = {}
    wandb_payload: dict[str, float] = {}

    for split_key, split_label, pairs, meta_dirs in targets:
        print(f"\n--- Running {split_label}: {len(pairs)} images ---")
        split_out_dir = output_dir / split_key if len(targets) > 1 else output_dir
        samples_dir = split_out_dir / "samples" if args.save_samples > 0 else None

        summary, per_image_rows = evaluate_external_dataset(
            model=model,
            criterion=criterion,
            pairs=pairs,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            threshold=args.threshold,
            save_samples=args.save_samples,
            samples_dir=samples_dir,
        )
        summary["split"] = split_key
        summary["checkpoint"] = str(args.checkpoint)
        summary["checkpoint_epoch"] = ckpt_meta.get("epoch")
        summary["checkpoint_best_val_dice"] = ckpt_meta.get("best_score")
        summary.update(meta_dirs)

        _save_split_outputs(split_label, summary, per_image_rows, split_out_dir, samples_dir)
        all_summaries[split_key] = summary

        for k, v in summary["dataset_level"].items():
            wandb_payload[f"{split_key}/{k}"] = v
        for k, v in summary["per_image"].items():
            wandb_payload[f"{split_key}_macro/{k}"] = v

    if len(all_summaries) > 1:
        comp_path = output_dir / "comparison_summary.json"
        with open(comp_path, "w", encoding="utf-8") as f:
            json.dump(all_summaries, f, indent=2)
        print(f"\nSaved combined comparison summary -> {comp_path}")

    if args.wandb:
        wandb_cfg = cfg["wandb"]
        logger = WandbLogger(
            entity=wandb_cfg["entity"],
            project=wandb_cfg["project"],
            run_name=args.run_name,
            config={
                "checkpoint": str(args.checkpoint),
                "eval_split": args.eval_split,
                "image_size": image_size,
                "threshold": args.threshold,
                "model": model_cfg,
            },
            tags=args.tags,
            enabled=True,
        )
        try:
            logger.log_summary_metrics(wandb_payload)
        finally:
            logger.finish()


if __name__ == "__main__":
    main()
