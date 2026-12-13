from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.datasets.augmentation import PRESETS, augment_pair
from src.datasets.splits import read_manifest


def image_tensor(image, size, mean, std):
    """Prepare an RGB input using the checkpoint's training normalization."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    if image.size != size:
        image = image.resize(size, Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
    if mean is not None:
        pixels = (pixels - torch.as_tensor(mean).view(3, 1, 1)) / torch.as_tensor(std).view(3, 1, 1)
    return pixels


class PolypDataset(Dataset):
    def __init__(
        self,
        data_dir,
        split_file,
        image_size=(256, 256),
        rgb_mean=None,
        rgb_std=None,
        *,
        augmentation="none",
    ):
        """Load paired Kvasir-SEG images and binary masks for a saved split.

        Args:
            data_dir: Kvasir-SEG directory containing images/ and masks/.
            split_file: Text file listing one image filename per line.
            image_size: Target size as (width, height).
        """
        if augmentation not in PRESETS:
            raise ValueError(f"Unknown augmentation: {augmentation}")
        self.augmentation = augmentation
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / "images"
        self.mask_dir = self.data_dir / "masks"
        self.image_size = image_size
        self.rgb_mean = self.rgb_std = None
        if rgb_mean is not None or rgb_std is not None:
            if (
                rgb_mean is None
                or rgb_std is None
                or len(rgb_mean) != 3
                or len(rgb_std) != 3
                or min(rgb_std) <= 0
            ):
                raise ValueError(
                    "RGB normalization requires three means and three positive standard deviations"
                )
            self.rgb_mean = torch.tensor(rgb_mean, dtype=torch.float32).view(3, 1, 1)
            self.rgb_std = torch.tensor(rgb_std, dtype=torch.float32).view(3, 1, 1)

        if split_file is None:
            self.filenames = []
            return
        self.filenames = read_manifest(Path(split_file))

    def __len__(self):
        return len(self.filenames)

    def pair_paths(self, filename: str) -> tuple[Path, Path]:
        """Resolve an image and its mask from the manifest filename."""
        return self.image_dir / filename, self.mask_dir / filename

    def __getitem__(self, idx):
        filename = self.filenames[idx]

        image_path, mask_path = self.pair_paths(filename)

        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
            image = image.resize(self.image_size, Image.Resampling.BILINEAR)

        with Image.open(mask_path) as mask_file:
            mask = mask_file.convert("L")
            mask = mask.resize(self.image_size, Image.Resampling.NEAREST)
        image, mask = augment_pair(image, mask, self.augmentation)
        image = image_tensor(image, self.image_size, self.rgb_mean, self.rgb_std)
        mask = (np.asarray(mask) >= 128).astype(np.float32)
        return image, torch.from_numpy(mask).unsqueeze(0)
