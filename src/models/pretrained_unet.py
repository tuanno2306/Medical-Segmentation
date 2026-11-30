import torch
from torch import nn
from torch.nn import functional as F

from .blocks import DoubleConv


class PretrainedUNet(nn.Module):
    """Decode four encoder skips and a bottleneck into full-resolution logits."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        channels = encoder.out_channels
        current = channels[-1]
        self.skip_blocks = nn.ModuleList()
        for skip, width in zip(reversed(channels[:-1]), (256, 128, 64, 32), strict=True):
            self.skip_blocks.append(DoubleConv(current + skip, width))
            current = width
        self.final_block = DoubleConv(current, 16)
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, images):
        *skips, x = self.encoder(images)
        for block, skip in zip(self.skip_blocks, reversed(skips), strict=True):
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = block(torch.cat((x, skip), dim=1))
        x = F.interpolate(x, size=images.shape[-2:], mode="nearest")
        return self.head(self.final_block(x))
