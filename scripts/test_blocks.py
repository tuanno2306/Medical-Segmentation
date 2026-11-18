import torch
from src.models.blocks import DoubleConv, Down, Up, OutConv

x = torch.randn(2, 64, 88, 88)

double_conv = DoubleConv(64, 128)
y = double_conv(x)
print("DoubleConv:", y.shape)

down = Down(64, 128)
y = down(x)
print("Down:", y.shape)

x1 = torch.randn(2, 128, 44, 44)
x2 = torch.randn(2, 64, 88, 88)

up = Up(192, 64, bilinear=True)
y = up(x1, x2)
print("Up:", y.shape)

out = OutConv(64, 1)
y = out(torch.randn(2, 64, 88, 88))
print("OutConv:", y.shape)