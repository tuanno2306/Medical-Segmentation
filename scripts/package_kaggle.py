"""Package the shared code, split manifests and Kvasir pairs for Kaggle."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from src.datasets.splits import SPLIT_DIR, training_splits

ROOT = Path(__file__).resolve().parents[1]


def package(data_dir: Path, destination: Path) -> None:
    """Write a fresh archive from an explicit list of project inputs."""
    splits = training_splits(SPLIT_DIR)
    files = [
        ROOT / name
        for name in (
            "requirements.txt",
            "requirements-sam.txt",
            "README.md",
            "notebooks/02_kaggle.ipynb",
            "docs/playbooks/experiments.md",
            "configs/README.md",
        )
    ]
    for directory, pattern in (("scripts", "*.py"), ("src", "*.py"), ("configs", "*.yaml")):
        files.extend(sorted((ROOT / directory).rglob(pattern)))
    files.extend(SPLIT_DIR / f"{name}.txt" for name in splits)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Choose another archive name: {destination}")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / "package.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            for path in files:
                bundle.write(path, Path("polyp-training") / path.relative_to(ROOT))
            for names in splits.values():
                for name in names:
                    for group in ("images", "masks"):
                        bundle.write(
                            data_dir / group / name,
                            f"polyp-training/data/raw/Kvasir-SEG/{group}/{name}",
                        )
        with ZipFile(archive) as bundle:
            corrupt = bundle.testzip()
            if corrupt:
                raise ValueError(f"Damaged archive entry: {corrupt}")
        archive.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/Kvasir-SEG")
    parser.add_argument("--output", type=Path, default=ROOT / "polyp-training.zip")
    args = parser.parse_args()
    package(args.data_dir, args.output)
    print(f"Saved {args.output} with 1,000 image-mask pairs")


if __name__ == "__main__":
    main()
