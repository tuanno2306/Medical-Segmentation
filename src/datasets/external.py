"""Pair local external dataset files by their stems."""

from pathlib import Path

from src.datasets.polyp_dataset import PolypDataset

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def index_images(directory: Path) -> dict[str, Path]:
    """Index image files and reject ambiguous stems."""
    paths = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            if path.stem in paths:
                raise ValueError(f"Duplicate stem {path.stem} in {directory}")
            paths[path.stem] = path
    return paths


class ExternalPolypDataset(PolypDataset):
    """Read external pairs with the same deterministic transform as Kvasir-SEG."""

    def __init__(self, images: Path, masks: Path, config: dict) -> None:
        super().__init__(
            images.parent,
            None,
            (config["image_size"],) * 2,
            config.get("rgb_mean"),
            config.get("rgb_std"),
        )
        self.images, self.masks = index_images(images), index_images(masks)
        if not self.images or self.images.keys() != self.masks.keys():
            missing = sorted(self.images.keys() - self.masks.keys())[:5]
            extra = sorted(self.masks.keys() - self.images.keys())[:5]
            raise ValueError(
                f"External pairs are empty or unmatched: missing={missing}, extra={extra}"
            )
        self.filenames = [path.name for path in self.images.values()]

    def pair_paths(self, filename: str) -> tuple[Path, Path]:
        """Find both external files even when their extensions differ."""
        stem = Path(filename).stem
        return self.images[stem], self.masks[stem]
