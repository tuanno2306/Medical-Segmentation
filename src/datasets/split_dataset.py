import json
from pathlib import Path
from sklearn.model_selection import train_test_split


def create_splits(image_dir, output_path, seed=42):
    image_dir = Path(image_dir)
    output_path = Path(output_path)

    image_names = sorted(
        p.stem for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    train_names, temp_names = train_test_split(
        image_names,
        test_size=0.2,
        random_state=seed,
        shuffle=True
    )

    val_names, test_names = train_test_split(
        temp_names,
        test_size=0.5,
        random_state=seed,
        shuffle=True
    )

    splits = {
        "train": sorted(train_names),
        "val": sorted(val_names),
        "test": sorted(test_names)
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=4)

    return splits