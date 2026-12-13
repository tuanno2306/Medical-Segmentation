"""Apply reproducible augmentation presets to paired images and masks."""

import random

from PIL import Image
from torchvision.transforms import ColorJitter, InterpolationMode
from torchvision.transforms import functional as F

PRESETS = ("none", "basic", "geometric", "polyp_full")


def augment_pair(
    image: Image.Image, mask: Image.Image, preset: str
) -> tuple[Image.Image, Image.Image]:
    """Apply shared geometry and optional RGB-only photometric transforms."""
    if preset == "none":
        return image, mask
    for flip in (F.hflip, F.vflip):
        if random.random() < 0.5:
            image, mask = flip(image), flip(mask)
    if preset in ("geometric", "polyp_full") and random.random() < 0.7:
        angle = random.uniform(-30, 30)
        shift = [round(size * 0.1) for size in image.size]
        translate = [random.randint(-limit, limit) for limit in shift]
        scale = random.uniform(0.85, 1.15)
        args = (angle, translate, scale, [0.0, 0.0])
        image = F.affine(image, *args, interpolation=InterpolationMode.BILINEAR, fill=0)
        mask = F.affine(mask, *args, interpolation=InterpolationMode.NEAREST, fill=0)
    if preset == "polyp_full":
        if random.random() < 0.7:
            image = ColorJitter(0.25, 0.25, 0.20, 0.03)(image)
        if random.random() < 0.2:
            sigma = random.uniform(0.1, 1.5)
            image = F.gaussian_blur(image, [3, 3], [sigma, sigma])
    return image, mask
