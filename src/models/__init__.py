from .unet import UNet


def build_model(config, *, pretrained=True):
    """Build the segmentation model specified by a saved experiment."""
    encoder = config.get("encoder", "scratch")
    if encoder in {f"segformer-b{i}" for i in range(6)}:
        from .segformer import SegFormer

        variant = encoder.split("-")[1]
        return SegFormer(
            backbone=f"nvidia/mit-{variant}",
            pretrained=pretrained,
            dropout=config.get("dropout", 0.0),
            freeze_encoder=config.get("freeze_encoder", False),
            saved_config=config.get("segformer_config"),
        )
    if encoder == "scratch":
        return UNet(base_channels=config["base_channels"])
    if encoder == "transunet":
        from .transunet import TransUNet

        options = ("embed_dim", "num_heads", "num_layers", "mlp_dim", "dropout")
        return TransUNet(
            pretrained=pretrained, **{key: config[key] for key in options if key in config}
        )
    if encoder == "resnet34":
        from .resnet34_unet import ResNet34UNet

        return ResNet34UNet(
            pretrained=pretrained,
            freeze_encoder=config.get("freeze_encoder", False),
            bilinear=config.get("bilinear", True),
            dropout=config.get("dropout", 0.0),
        )
    if encoder == "resnet50":
        from .resnet50_unet import ResNet50UNet

        return ResNet50UNet(pretrained=pretrained)
    if encoder == "efficientnet-b0":
        from .efficientnet_encoder import EfficientNetB0Encoder
        from .pretrained_unet import PretrainedUNet

        return PretrainedUNet(EfficientNetB0Encoder(pretrained=pretrained))
    raise ValueError(f"Encoder {encoder!r} has no registered U-Net implementation")
