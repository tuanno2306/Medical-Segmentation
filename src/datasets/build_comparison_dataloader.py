import json
from pathlib import Path

from torch.utils.data import DataLoader

from src.datasets.comparison_dataset import ComparisonPolypDataset
from src.datasets.comparison_transforms import get_comparison_transforms


def build_comparison_dataloaders(
    data_dir="data/raw/Kvasir-SEG",
    split_path="data/splits/kvasir_split.json",
    image_size=256,
    batch_size=4,
    num_workers=0
):
    with open(split_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    data_dir = Path(data_dir)
    transform = get_comparison_transforms(image_size)

    def create_dataset(split):
        return ComparisonPolypDataset(
            image_dir=data_dir / "images",
            mask_dir=data_dir / "masks",
            transform=transform,
            sample_names=splits[split]
        )

    train_dataset = create_dataset("train")
    val_dataset = create_dataset("val")
    test_dataset = create_dataset("test")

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