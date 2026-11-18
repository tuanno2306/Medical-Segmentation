from src.datasets.split_dataset import create_splits

splits = create_splits(
    image_dir="data/raw/Kvasir-SEG/images",
    output_path="data/splits/kvasir_split.json",
    seed=42
)

for name, samples in splits.items():
    print(f"{name}: {len(samples)} images")