"""Unit tests for external dataset evaluation script."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from scripts.evaluate import (
    collect_image_mask_pairs,
    evaluate_external_dataset,
    parse_args,
    resolve_internal_test_pairs,
)


def _create_synthetic_dataset(root: Path, n: int = 4) -> tuple[Path, Path]:
    img_dir = root / "Original"
    mask_dir = root / "Ground Truth"
    img_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    for i in range(1, n + 1):
        img = np.full((32, 32, 3), (i * 20) % 256, dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:24, 8:24] = 255
        Image.fromarray(img).save(img_dir / f"{i}.png")
        Image.fromarray(mask).save(mask_dir / f"{i}.png")

    return img_dir, mask_dir


def test_parse_args_supports_local_and_hf_flags() -> None:
    args = parse_args(
        [
            "--checkpoint",
            "outputs/best_model/best_model.pth",
            "--eval_split",
            "both",
            "--hf_dataset",
            "berkaytrhn/cvc-clinicdb",
            "--batch_size",
            "16",
            "--save_samples",
            "4",
        ]
    )
    assert args.checkpoint == "outputs/best_model/best_model.pth"
    assert args.eval_split == "both"
    assert args.hf_dataset == "berkaytrhn/cvc-clinicdb"
    assert args.batch_size == 16
    assert args.save_samples == 4


def test_resolve_internal_test_pairs_matches_split_ratio(tmp_path: Path) -> None:
    img_dir, mask_dir = _create_synthetic_dataset(tmp_path, n=10)
    cfg = {
        "data": {
            "images_dir": str(img_dir),
            "masks_dir": str(mask_dir),
            "train_ratio": 0.8,
            "val_ratio": 0.1,
            "test_ratio": 0.1,
            "seed": 42,
        }
    }
    test_pairs = resolve_internal_test_pairs(cfg)
    assert len(test_pairs) == 1


def test_collect_and_evaluate_synthetic_external_dataset(tmp_path: Path) -> None:
    img_dir, mask_dir = _create_synthetic_dataset(tmp_path, n=4)
    pairs = collect_image_mask_pairs(img_dir, mask_dir)
    assert len(pairs) == 4

    model = nn.Conv2d(3, 1, kernel_size=1)
    criterion = nn.BCEWithLogitsLoss()
    samples_dir = tmp_path / "samples"

    summary, rows = evaluate_external_dataset(
        model=model,
        criterion=criterion,
        pairs=pairs,
        image_size=32,
        batch_size=2,
        num_workers=0,
        device=torch.device("cpu"),
        threshold=0.5,
        save_samples=2,
        samples_dir=samples_dir,
    )

    assert summary["num_images"] == 4
    assert len(rows) == 4
    assert 0.0 <= summary["dataset_level"]["dice"] <= 1.0
    assert 0.0 <= summary["per_image"]["dice_mean"] <= 1.0
    saved_strips = list(samples_dir.glob("*.png"))
    assert len(saved_strips) == 2
