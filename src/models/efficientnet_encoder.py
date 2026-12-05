from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class EfficientNetB0Encoder(nn.Module):
    """Return four skip tensors and a bottleneck in decreasing spatial order."""

    out_channels = (16, 24, 40, 112, 320)

    def __init__(self, pretrained=True):
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        # Omit the final 1x1 expansion used by the classification head.
        self.features = efficientnet_b0(weights=weights).features[:-1]

    def forward(self, x):
        outputs = []
        for index, stage in enumerate(self.features):
            x = stage(x)
            if index in (1, 2, 3, 5, 7):
                outputs.append(x)
        return tuple(outputs)
