"""Train a binary segmentation model. Run from the project root: python -m scripts.train."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets.polyp_dataset import PolypDataset
from src.datasets.splits import fingerprint, training_splits
from src.engine.losses import build_loss
from src.engine.optimization import build_optimizer, build_scheduler
from src.engine.trainer import fit
from src.models import build_model
from src.utils.training_config import loss_options, parse_args


def prepare_run(args: argparse.Namespace, device: torch.device) -> tuple:
    """Build loaders and save the resolved configuration."""
    config = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    splits = training_splits(args.split_dir)
    config["split_hash_format"] = "sorted-filenames-v1"
    config["split_sha256"] = {name: fingerprint(ids) for name, ids in splits.items()}
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Choose a fresh --run-name or --output-dir: {args.output_dir}")
    datasets = {
        split: PolypDataset(
            args.data_dir,
            args.split_dir / f"{split}.txt",
            (args.image_size,) * 2,
            rgb_mean=args.rgb_mean,
            rgb_std=args.rgb_std,
            augmentation=args.augmentation if split == "train" else "none",
        )
        for split in ("train", "val")
    }
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            generator=torch.Generator().manual_seed(args.seed),
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
        )
        for split, dataset in datasets.items()
    }
    model = build_model(config, pretrained=args.pretrained).to(device)
    if args.encoder.startswith("segformer-"):
        config["segformer_config"] = model.model.config.to_dict()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "config.yaml").open("x", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    return model, loaders, config


def main() -> None:
    """Run the shared training pipeline."""
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = build_loss(args.loss, **loss_options(args))
    model, loaders, config = prepare_run(args, device)
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)
    run = None
    if args.wandb:
        try:
            import wandb
        except ImportError as exc:
            raise SystemExit("Install wandb to use --wandb: pip install wandb") from exc
        run = wandb.init(
            entity=args.wandb_entity, project=args.wandb_project, name=args.run_name, config=config
        )

    try:
        fit(model, loaders, criterion, optimizer, scheduler, config, device, args.output_dir, run)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
