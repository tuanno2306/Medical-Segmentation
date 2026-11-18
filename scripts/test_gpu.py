import torch
from src.models.unet import UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("CUDA available:", torch.cuda.is_available())
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
    ), "GB")

model = UNet().to(device)
x = torch.randn(2, 3, 352, 352).to(device)

with torch.no_grad():
    y = model(x)

print("Output device:", y.device)
print("Output shape:", y.shape)