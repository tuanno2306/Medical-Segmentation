import json
from pathlib import Path
from torch.utils.data import DataLoader

from src.datasets.polyp_dataset import PolypDataset
from src.datasets.transforms import (
    get_train_transforms,
    get_valid_transforms
)


def build_dataloaders(
    data_dir="data/raw/Kvasir-SEG",
    split_path="data/splits/kvasir_split.json",
    batch_size=2,
    num_workers=0
):
    with open(split_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    data_dir = Path(data_dir)

    train_dataset = PolypDataset(
        image_dir=data_dir / "images",
        mask_dir=data_dir / "masks",
        transform=get_train_transforms(),
        sample_names=splits["train"]
    )

    val_dataset = PolypDataset(
        image_dir=data_dir / "images",
        mask_dir=data_dir / "masks",
        transform=get_valid_transforms(),
        sample_names=splits["val"]
    )

    test_dataset = PolypDataset(
        image_dir=data_dir / "images",
        mask_dir=data_dir / "masks",
        transform=get_valid_transforms(),
        sample_names=splits["test"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
