from src.models.pretrained_unet import ResNet50UNet


def build_model(encoder_id="resnet50", pretrained=True):
    if encoder_id == "resnet50":
        return ResNet50UNet(pretrained=pretrained)

    raise ValueError(f"Unsupported encoder: {encoder_id}")
