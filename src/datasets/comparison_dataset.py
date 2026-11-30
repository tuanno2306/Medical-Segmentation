from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class ComparisonPolypDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        transform=None,
        sample_names=None
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform

        extensions = {".jpg", ".jpeg", ".png"}

        image_paths = {
            p.stem: p for p in self.image_dir.iterdir()
            if p.suffix.lower() in extensions
        }
        mask_paths = {
            p.stem: p for p in self.mask_dir.iterdir()
            if p.suffix.lower() in extensions
        }

        names = sorted(image_paths) if sample_names is None else sample_names

        self.samples = []

        for name in names:
            if name not in image_paths:
                raise FileNotFoundError(f"Missing image: {name}")
            if name not in mask_paths:
                raise FileNotFoundError(f"Missing mask: {name}")

            self.samples.append((image_paths[name], mask_paths[name]))

        if not self.samples:
            raise ValueError("Dataset is empty")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise RuntimeError(f"Cannot read sample: {image_path.stem}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]
        else:
            raise ValueError("A comparison transform is required")

        mask = (mask >= 128).float().unsqueeze(0)

        return image.float(), mask
