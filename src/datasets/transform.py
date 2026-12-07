"""Joint image and mask transformations for polyp segmentation."""

from __future__ import annotations

import random

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

VALID_AUGMENTATIONS = ("none", "basic", "geometric", "polyp_full")


class SegmentationTransform:
    """Resize, optionally augment, and normalize paired (image, mask) inputs.

    Supported ``augmentation`` presets (applied only when ``is_train=True``):
      - ``"none"``: deterministic resize + normalize only.
      - ``"basic"``: random horizontal and vertical flips (p=0.5 each).
      - ``"geometric"``: ``basic`` + random affine (rotation +/-30 deg,
        translation +/-10%, scale [0.85, 1.15], p=0.7).
      - ``"polyp_full"``: ``geometric`` + mild endoscopic photometric jitter
        (ColorJitter p=0.7 with small hue=0.03, GaussianBlur p=0.2).
    """

    def __init__(
        self,
        image_size: int = 256,
        is_train: bool = True,
        augmentation: str = "basic",
    ) -> None:
        aug_name = augmentation.strip().lower()
        if aug_name not in VALID_AUGMENTATIONS:
            raise ValueError(
                f"Unsupported augmentation '{augmentation}'. "
                f"Choose from: {', '.join(VALID_AUGMENTATIONS)}."
            )
        self.image_size = image_size
        self.is_train = is_train
        self.augmentation = aug_name
        self._color_jitter = T.ColorJitter(
            brightness=0.25,
            contrast=0.25,
            saturation=0.20,
            hue=0.03,
        )

    def _apply_flips(
        self, image: Image.Image, mask: Image.Image
    ) -> tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        if random.random() < 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        return image, mask

    def _apply_geometric(
        self, image: Image.Image, mask: Image.Image
    ) -> tuple[Image.Image, Image.Image]:
        if random.random() < 0.7:
            angle = random.uniform(-30.0, 30.0)
            max_shift = int(round(0.10 * self.image_size))
            translate = [
                random.randint(-max_shift, max_shift),
                random.randint(-max_shift, max_shift),
            ]
            scale = random.uniform(0.85, 1.15)
            image = TF.affine(
                image,
                angle=angle,
                translate=translate,
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
            mask = TF.affine(
                mask,
                angle=angle,
                translate=translate,
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.NEAREST,
                fill=0,
            )
        return image, mask

    def _apply_photometric(self, image: Image.Image) -> Image.Image:
        if random.random() < 0.7:
            image = self._color_jitter(image)
        if random.random() < 0.2:
            sigma = random.uniform(0.1, 1.5)
            image = TF.gaussian_blur(image, kernel_size=[3, 3], sigma=[sigma, sigma])
        return image

    def __call__(
        self, image: Image.Image, mask: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor]:
        size = [self.image_size, self.image_size]
        image = TF.resize(image, size, interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, size, interpolation=InterpolationMode.NEAREST)

        if self.is_train and self.augmentation != "none":
            image, mask = self._apply_flips(image, mask)
            if self.augmentation in ("geometric", "polyp_full"):
                image, mask = self._apply_geometric(image, mask)
            if self.augmentation == "polyp_full":
                image = self._apply_photometric(image)

        image_tensor = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        mask_tensor = (TF.to_tensor(mask) >= 0.5).float()
        return image_tensor, mask_tensor
