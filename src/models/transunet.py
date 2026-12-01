import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet50, ResNet50_Weights

from src.models.blocks import DoubleConv


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class TransformerBottleneck(nn.Module):
    def __init__(
        self,
        in_channels=2048,
        embed_dim=384,
        num_heads=6,
        num_layers=6,
        mlp_dim=1536,
        dropout=0.1
    ):
        super().__init__()

        self.projection = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=1
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(1, embed_dim, 8, 8)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.norm = nn.LayerNorm(embed_dim)

        self.output_projection = nn.Conv2d(
            embed_dim,
            in_channels,
            kernel_size=1
        )

        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02
        )

    def forward(self, x):
        x = self.projection(x)

        position = F.interpolate(
            self.position_embedding,
            size=x.shape[2:],
            mode="bicubic",
            align_corners=False
        )

        x = x + position

        batch_size, channels, height, width = x.shape

        x = x.flatten(2).transpose(1, 2)

        x = self.transformer(x)
        x = self.norm(x)

        x = x.transpose(1, 2).reshape(
            batch_size,
            channels,
            height,
            width
        )

        return self.output_projection(x)


class TransUNet(nn.Module):
    def __init__(
        self,
        pretrained=True,
        n_classes=1,
        embed_dim=384,
        num_heads=6,
        num_layers=6,
        mlp_dim=1536,
        dropout=0.1
    ):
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

        self.transformer = TransformerBottleneck(
            in_channels=2048,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            mlp_dim=mlp_dim,
            dropout=dropout
        )

        self.decoder1 = DecoderBlock(2048, 1024, 256)
        self.decoder2 = DecoderBlock(256, 512, 128)
        self.decoder3 = DecoderBlock(128, 256, 64)
        self.decoder4 = DecoderBlock(64, 64, 32)
        self.decoder5 = DecoderBlock(32, 3, 16)

        self.output = nn.Conv2d(
            16,
            n_classes,
            kernel_size=1
        )

    def forward(self, x):
        input_image = x

        x1 = self.encoder_conv1(x)

        x2 = self.encoder_layer1(
            self.encoder_maxpool(x1)
        )

        x3 = self.encoder_layer2(x2)
        x4 = self.encoder_layer3(x3)
        x5 = self.encoder_layer4(x4)

        x = self.transformer(x5)

        x = self.decoder1(x, x4)
        x = self.decoder2(x, x3)
        x = self.decoder3(x, x2)
        x = self.decoder4(x, x1)
        x = self.decoder5(x, input_image)

        return self.output(x)