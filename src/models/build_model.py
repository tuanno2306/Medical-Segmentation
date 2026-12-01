from src.models.pretrained_unet import ResNet50UNet
from src.models.transunet import TransUNet


def build_model(encoder_id="resnet50", pretrained=True, **kwargs):
    if encoder_id == "resnet50":
        return ResNet50UNet(pretrained=pretrained)

    if encoder_id == "transunet":
        return TransUNet(pretrained=pretrained, **kwargs)

    raise ValueError(f"Unsupported encoder: {encoder_id}")