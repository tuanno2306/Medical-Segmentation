from torch.utils.data import DataLoader

from src.datasets.polyp_dataset import PolypDataset
from src.datasets.transforms import (
    get_train_transforms,
    get_valid_transforms
)


ROOT = "data/raw/Kvasir-SEG"

train_dataset = PolypDataset(
    image_dir=f"{ROOT}/images",
    mask_dir=f"{ROOT}/masks",
    transform=get_train_transforms()
)

valid_dataset = PolypDataset(
    image_dir=f"{ROOT}/images",
    mask_dir=f"{ROOT}/masks",
    transform=get_valid_transforms()
)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

images, masks = next(iter(train_loader))

print("Dataset size:", len(train_dataset))
print("Images shape:", images.shape)
print("Masks shape:", masks.shape)

print("Image dtype:", images.dtype)
print("Mask dtype:", masks.dtype)

print("Image range:", images.min().item(), images.max().item())
print("Mask values:", masks.unique())