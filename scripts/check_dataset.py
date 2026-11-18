from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path("data/raw/Kvasir-SEG")
IMAGE_DIR = ROOT / "images"
MASK_DIR = ROOT / "masks"

image_files = sorted(IMAGE_DIR.glob("*.jpg"))
mask_files = sorted(MASK_DIR.glob("*.jpg"))

image_names = {p.stem for p in image_files}
mask_names = {p.stem for p in mask_files}

missing_masks = image_names - mask_names
missing_images = mask_names - image_names

print("Number of images:", len(image_files))
print("Number of masks:", len(mask_files))
print("Images without masks:", len(missing_masks))
print("Masks without images:", len(missing_images))

if image_files:
    image = Image.open(image_files[0]).convert("RGB")
    mask = Image.open(MASK_DIR / f"{image_files[0].stem}.jpg").convert("L")

    mask_array = np.array(mask)

    print("\nSample image size:", image.size)
    print("Sample mask size:", mask.size)
    print("Mask pixel values:", np.unique(mask_array)[:20])

if len(image_files) == 1000 and len(mask_files) == 1000:
    print("\nDataset count: OK")

if not missing_masks and not missing_images:
    print("Image-mask matching: OK")
