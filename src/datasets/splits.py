"""Validate the fixed Kvasir-SEG manifests and identify checkpoint splits."""

import hashlib
from pathlib import Path

SPLIT_DIR = Path(__file__).resolve().parents[2] / "data" / "splits"
# SHA256 of sorted UTF-8 filenames joined with LF, independent of Git line endings.
MAIN_SPLITS = {
    "train": "e8217021fcb6839f902955d9298c8f48e0f2225ce90b1b14b465118d51af3f5d",
    "val": "6ce477d84fa1703122d830dafa33da793efef95a115ec8bb415ababe84fb1188",
    "test": "4a41d9867a74c6f57ed6a24976445a8424d3dfef74a5711c35ed57f4e1540666",
}


def fingerprint(names: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode("utf-8")).hexdigest()


def read_manifest(path: Path) -> list[str]:
    names = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if not names or any(Path(name).name != name or not Path(name).suffix for name in names):
        raise ValueError(f"Expected image filenames in {path}")
    if len({Path(name).stem.casefold() for name in names}) != len(names):
        raise ValueError(f"Duplicate image IDs in {path}")
    if path.resolve().parent == SPLIT_DIR and path.stem in MAIN_SPLITS:
        if fingerprint(names) != MAIN_SPLITS[path.stem]:
            raise ValueError(f"Restore the committed split from main: {path}")
    return names


def training_splits(directory: Path) -> dict[str, list[str]]:
    splits = {}
    seen = set()
    for split in MAIN_SPLITS:
        path = directory / f"{split}.txt"
        if split == "test" and directory.resolve() != SPLIT_DIR and not path.exists():
            continue
        names = read_manifest(path)
        ids = {Path(name).stem.casefold() for name in names}
        if ids & seen:
            raise ValueError(f"Overlapping image IDs in {path}: {sorted(ids & seen)[:3]}")
        seen.update(ids)
        splits[split] = names
    return splits


def verify_split(config: dict, path: Path, names: list[str]) -> str:
    """Match the selected manifest against the training record, including older byte hashes."""
    if config.get("training_protocol") == "tuan1":
        return "incompatible-tuan1"
    expected = config.get("split_sha256", {})
    if not expected:
        return "unverified-legacy"
    actual = fingerprint(names)
    if config.get("split_hash_format") != "sorted-filenames-v1":
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        hashes = {hashlib.sha256(b).hexdigest() for b in (raw, raw.replace(b"\n", b"\r\n"))}
        if expected.get(path.stem) not in hashes:
            raise ValueError(f"Checkpoint split mismatch: {path}")
        return "verified-legacy-file"
    if expected.get(path.stem) != actual:
        raise ValueError(f"Checkpoint split mismatch: {path}")
    if actual == MAIN_SPLITS.get(path.stem) and expected != MAIN_SPLITS:
        raise ValueError("Checkpoint training splits differ from main")
    return "verified"
