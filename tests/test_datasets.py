"""Unit tests for dataset transformations and augmentation presets."""

import random

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from src.datasets.transform import VALID_AUGMENTATIONS, SegmentationTransform


def _sample_image_and_mask(size: tuple[int, int] = (128, 96)) -> tuple[Image.Image, Image.Image]:
    w, h = size
    rng = np.random.default_rng(0)
    img_arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    mask_arr = np.zeros((h, w), dtype=np.uint8)
    mask_arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255
    return Image.fromarray(img_arr, mode="RGB"), Image.fromarray(mask_arr, mode="L")


@pytest.mark.parametrize("preset", VALID_AUGMENTATIONS)
def test_augmentation_presets_preserve_shapes_and_binary_mask(preset: str) -> None:
    random.seed(42)
    torch.manual_seed(42)
    tf = SegmentationTransform(image_size=64, is_train=True, augmentation=preset)
    img, mask = _sample_image_and_mask()

    for _ in range(10):
        img_t, mask_t = tf(img, mask)
        assert img_t.shape == (3, 64, 64)
        assert mask_t.shape == (1, 64, 64)
        assert img_t.dtype == torch.float32
        assert mask_t.dtype == torch.float32
        unique_vals = set(torch.unique(mask_t).tolist())
        assert unique_vals.issubset({0.0, 1.0})


@pytest.mark.parametrize("preset", VALID_AUGMENTATIONS)
def test_eval_mode_is_deterministic_regardless_of_augmentation(preset: str) -> None:
    tf = SegmentationTransform(image_size=64, is_train=False, augmentation=preset)
    img, mask = _sample_image_and_mask()

    img1, mask1 = tf(img, mask)
    img2, mask2 = tf(img, mask)
    assert torch.allclose(img1, img2)
    assert torch.equal(mask1, mask2)


def test_invalid_augmentation_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported augmentation"):
        SegmentationTransform(image_size=64, is_train=True, augmentation="invalid_aug")


@pytest.mark.parametrize(
    "cfg_path,expected_aug,expected_run",
    [
        ("configs/aug_geometric.yaml", "geometric", "aug-geometric"),
        ("configs/aug_polyp_full.yaml", "polyp_full", "aug-polyp-full"),
    ],
)
def test_augmentation_yaml_configs(
    cfg_path: str, expected_aug: str, expected_run: str
) -> None:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["model"]["backbone"] == "nvidia/mit-b4"
    assert cfg["training"]["loss"] == "bce"
    assert cfg["training"]["encoder_lr"] == pytest.approx(6.0e-5)
    assert cfg["training"]["decoder_lr"] == pytest.approx(6.0e-5)
    assert cfg["data"]["augmentation"] == expected_aug
    assert cfg["wandb"]["run_name"] == expected_run
    assert cfg["external_test"]["enabled"] is True
    assert cfg["external_test"]["hf_dataset"] == "berkaytrhn/cvc-clinicdb"
