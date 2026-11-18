from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path("data/raw/Kvasir-SEG")

image_path = sorted((ROOT / "images").glob("*.jpg"))[0]
mask_path = ROOT / "masks" / image_path.name

image = Image.open(image_path).convert("RGB")
mask = Image.open(mask_path).convert("L")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image)
axes[0].set_title("Original Image")

axes[1].imshow(mask, cmap="gray")
axes[1].set_title("Ground Truth Mask")

axes[2].imshow(image)
axes[2].imshow(mask, cmap="Reds", alpha=0.4)
axes[2].set_title("Overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
