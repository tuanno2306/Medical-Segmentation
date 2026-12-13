"""Regression checks for the shared comparison protocol."""

import sys
from pathlib import Path

import pytest
import torch

from scripts.summarize_results import comparison_row
from scripts.train import prepare_run
from src.datasets.splits import (
    MAIN_SPLITS,
    SPLIT_DIR,
    fingerprint,
    read_manifest,
    training_splits,
    verify_split,
)
from src.engine import trainer
from src.utils.training_config import parse_args


def options(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["train", *args])
    return parse_args()


@pytest.mark.parametrize("model", ["resnet34", "segformer-b4", "transunet"])
def test_shared_training_options(model, monkeypatch):
    base = options(monkeypatch)
    run = options(monkeypatch, "--encoder", model)
    if model == "segformer-b4":
        preset = options(monkeypatch, "--config", "configs/segformer_b4.yaml")
        assert vars(run) | {"config": preset.config} == vars(preset)
    assert run.pretrained and not base.pretrained
    assert run.batch_size == (2 if model == "transunet" else 4)
    for field in (
        "optimizer",
        "learning_rate",
        "epochs",
        "loss",
        "seed",
        "threshold",
        "rgb_mean",
        "rgb_std",
        "weight_decay",
        "scheduler",
        "augmentation",
        "early_stopping_patience",
        "encoder_lr",
        "decoder_lr",
    ):
        assert getattr(run, field) == getattr(base, field)
    assert (run.optimizer, run.learning_rate, run.scheduler, run.augmentation) == (
        "adam",
        1e-4,
        "none",
        "none",
    )
    assert run.early_stopping_patience is None


@pytest.mark.parametrize(
    "bad", ["optimizer: admaw", "lern_rate: 0.1", "epochs: true", "scheduler: bogus"]
)
def test_bad_yaml_fails_before_training(tmp_path, monkeypatch, bad):
    path = tmp_path / "config.yaml"
    path.write_text(bad)
    with pytest.raises(SystemExit):
        options(monkeypatch, "--config", str(path))


def test_global_lr_replaces_group_rates(monkeypatch):
    args = options(
        monkeypatch, "--config", "configs/grid/gs1-best.yaml", "--learning-rate", "0.003"
    )
    assert args.learning_rate == 0.003
    assert args.encoder_lr is args.decoder_lr is None


def test_split_integrity_across_platforms(tmp_path):
    splits = training_splits(SPLIT_DIR)
    expected = {k: fingerprint(names) for k, names in splits.items()}
    assert expected == MAIN_SPLITS
    config = {"split_sha256": expected, "split_hash_format": "sorted-filenames-v1"}
    test = tmp_path / "test.txt"
    test.write_bytes("\r\n".join(splits["test"]).encode())
    assert verify_split(config, test, read_manifest(test)) == "verified"
    test.write_text(splits["train"][0])
    with pytest.raises(ValueError, match="mismatch"):
        verify_split(config, test, read_manifest(test))
    (tmp_path / "train.txt").write_text(splits["train"][0])
    (tmp_path / "val.txt").write_text(splits["val"][0])
    with pytest.raises(ValueError, match="Overlapping"):
        training_splits(tmp_path)


def test_prevent_overwriting_an_existing_run(tmp_path, monkeypatch):
    args = options(monkeypatch, "--output-dir", str(tmp_path))
    (tmp_path / "best.pt").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        prepare_run(args, torch.device("cpu"))
    assert (tmp_path / "best.pt").read_bytes() == b"keep"


def test_table_uses_macro_and_checks_protocol(monkeypatch):
    config = vars(options(monkeypatch))
    config["split_sha256"] = MAIN_SPLITS
    rows = [
        dict(filename=name, tp=1, fp=0, fn=0, tn=1)
        for name in read_manifest(SPLIT_DIR / "test.txt")
    ]
    rows[0].update(tp=0, fn=100)
    result = dict(
        training=config,
        split_status="verified",
        aggregation="macro",
        per_image=rows,
        checkpoint_epoch=54,
    )
    assert comparison_row(result)["dice"] == pytest.approx(0.99)
    result["split_status"] = "incompatible-tuan1"
    with pytest.raises(ValueError):
        comparison_row(result, True)


def test_earliest_best_dice_wins_ties(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(trainer, "run_epoch", lambda *a, **kw: {"dice": 0.6})
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.Adam(model.parameters())
    cfg = dict(epochs=2, threshold=0.5, early_stopping_patience=None)
    trainer.fit(model, {"train": [], "val": []}, None, opt, None, cfg, "cpu", tmp_path)
    assert torch.load(tmp_path / "best.pt", weights_only=True)["epoch"] == 1
    assert torch.load(tmp_path / "last.pt", weights_only=True)["epoch"] == 2
