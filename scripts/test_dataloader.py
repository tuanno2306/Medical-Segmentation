import torch
from src.datasets.build_dataloader import build_dataloaders

train_loader, val_loader, test_loader = build_dataloaders(
    batch_size=2,
    num_workers=0
)

print("Train samples:", len(train_loader.dataset))
print("Validation samples:", len(val_loader.dataset))
print("Test samples:", len(test_loader.dataset))

images, masks = next(iter(train_loader))

print("Images shape:", images.shape)
print("Masks shape:", masks.shape)
print("Image dtype:", images.dtype)
print("Mask dtype:", masks.dtype)
print("Image device before transfer:", images.device)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
images = images.to(device)
masks = masks.to(device)

print("Image device after transfer:", images.device)
print("Mask device after transfer:", masks.device)
