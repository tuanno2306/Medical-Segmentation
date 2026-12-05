"""ResNet50 U-Net from the hiu branch (26f80b8), with checkpoint-compatible decoder blocks."""

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()

        if mid_channels is None:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):
        x = nn.functional.interpolate(
            x,
            size=skip.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet50UNet(nn.Module):
    def __init__(self, pretrained=True, n_classes=1):
        super().__init__()

        weights = (
            ResNet50_Weights.IMAGENET1K_V2
            if pretrained else None
        )

        backbone = resnet50(weights=weights)

        self.encoder_conv1 = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu
        )
        self.encoder_maxpool = backbone.maxpool
        self.encoder_layer1 = backbone.layer1
        self.encoder_layer2 = backbone.layer2
        self.encoder_layer3 = backbone.layer3
        self.encoder_layer4 = backbone.layer4

        self.decoder1 = DecoderBlock(2048, 1024, 256)
        self.decoder2 = DecoderBlock(256, 512, 128)
        self.decoder3 = DecoderBlock(128, 256, 64)
        self.decoder4 = DecoderBlock(64, 64, 32)
        self.decoder5 = DecoderBlock(32, 3, 16)

        self.output = nn.Conv2d(16, n_classes, kernel_size=1)

    def forward(self, x):
        input_image = x

        x1 = self.encoder_conv1(x)
        x2 = self.encoder_layer1(
            self.encoder_maxpool(x1)
        )
        x3 = self.encoder_layer2(x2)
        x4 = self.encoder_layer3(x3)
        x5 = self.encoder_layer4(x4)

        x = self.decoder1(x5, x4)
        x = self.decoder2(x, x3)
        x = self.decoder3(x, x2)
        x = self.decoder4(x, x1)
        x = self.decoder5(x, input_image)

        return self.output(x)
