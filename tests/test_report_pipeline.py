"""Check loss gradients, geometric alignment, and external scoring on synthetic data."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.datasets.augmentation import augment_pair
from src.datasets.external import ExternalPolypDataset
from src.engine.evaluator import evaluate_dataset
from src.engine.losses import REPORT_LOSSES, build_loss
from src.metrics.report_metrics import summarize


@pytest.mark.parametrize("name", REPORT_LOSSES)
def test_report_loss_has_finite_gradient(name: str) -> None:
    logits = torch.zeros(2, 1, 8, 8, requires_grad=True)
    masks = torch.zeros_like(logits)
    masks[:, :, 2:6, 2:6] = 1
    options = {"alpha": 0.3, "beta": 0.7} if "tversky" in name else {}
    if name == "focal_tversky":
        options["tversky_power"] = 1.3
    loss = build_loss(name, **options)(logits, masks)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_geometry_keeps_image_and_mask_aligned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(random, "random", lambda: 0.0)
    monkeypatch.setattr(random, "uniform", lambda lo, hi: (lo + hi) / 2)
    monkeypatch.setattr(random, "randint", lambda lo, hi: hi)
    pixels = np.zeros((32, 32), dtype=np.uint8)
    pixels[5:12, 14:25] = 255
    mask = Image.fromarray(pixels)
    image, target = augment_pair(mask.convert("RGB"), mask, "geometric")
    np.testing.assert_array_equal(np.asarray(image)[:, :, 0], np.asarray(target))
    assert not np.array_equal(pixels, np.asarray(target))


def test_external_scoring_pairs_extensions_and_reports_metrics(tmp_path: Path) -> None:
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(images / "sample.png")
    Image.new("L", (8, 8), 255).save(masks / "sample.tif")
    data = ExternalPolypDataset(images, masks, {"image_size": 8})
    model = torch.nn.Conv2d(3, 1, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.fill_(1)
    rows, predictions = evaluate_dataset(model, data, torch.device("cpu"), 1, 0.5)
    assert len(rows) == len(predictions) == 1
    assert summarize(rows)["micro"] == dict.fromkeys(
        ("dice", "iou", "precision", "recall", "accuracy"), 1.0
    )
    (masks / "sample.tif").unlink()
    with pytest.raises(ValueError, match="unmatched"):
        ExternalPolypDataset(images, masks, {"image_size": 8})
