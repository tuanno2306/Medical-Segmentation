import torch
from src.models.unet import UNet

model = UNet(n_channels=3, n_classes=1)

x = torch.randn(2, 3, 352, 352)

with torch.no_grad():
    y = model(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Trainable parameters:", sum(
    p.numel() for p in model.parameters() if p.requires_grad
))