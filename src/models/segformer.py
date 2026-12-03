"""SegFormer architecture backed by HuggingFace Transformers MiT encoder."""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


_MIT_VARIANT_CONFIGS: dict[str, dict[str, Any]] = {
    "nvidia/mit-b0": {
        "depths": [2, 2, 2, 2],
        "hidden_sizes": [32, 64, 160, 256],
        "decoder_hidden_size": 256,
    },
    "nvidia/mit-b1": {
        "depths": [2, 2, 2, 2],
        "hidden_sizes": [64, 128, 320, 512],
        "decoder_hidden_size": 256,
    },
    "nvidia/mit-b2": {
        "depths": [3, 4, 6, 3],
        "hidden_sizes": [64, 128, 320, 512],
        "decoder_hidden_size": 768,
    },
    "nvidia/mit-b3": {
        "depths": [3, 4, 18, 3],
        "hidden_sizes": [64, 128, 320, 512],
        "decoder_hidden_size": 768,
    },
    "nvidia/mit-b4": {
        "depths": [3, 8, 27, 3],
        "hidden_sizes": [64, 128, 320, 512],
        "decoder_hidden_size": 768,
    },
    "nvidia/mit-b5": {
        "depths": [3, 6, 40, 3],
        "hidden_sizes": [64, 128, 320, 512],
        "decoder_hidden_size": 768,
    },
}


class SegFormer(nn.Module):
    """SegFormer segmentation model using HuggingFace Transformers.

    Wraps ``SegformerForSemanticSegmentation`` to provide the same interface as
    ``ResNet34UNet``: arbitrary ``in_channels``, full-resolution output logits,
    encoder freezing/unfreezing, and differential encoder/decoder LR groups.
    """

    def __init__(
        self,
        backbone: str = "nvidia/mit-b2",
        in_channels: int = 3,
        num_classes: int = 1,
        pretrained: bool = True,
        freeze_encoder: bool = False,
        dropout: float = 0.0,
        saved_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")

        self.backbone_name = backbone

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                backbone,
                num_labels=num_classes,
                classifier_dropout_prob=dropout,
                ignore_mismatched_sizes=True,
            )
        elif saved_config is not None:
            self.model = SegformerForSemanticSegmentation(SegformerConfig.from_dict(saved_config))
        else:
            variant_kwargs = _MIT_VARIANT_CONFIGS.get(
                backbone, _MIT_VARIANT_CONFIGS["nvidia/mit-b2"]
            )
            config = SegformerConfig(
                num_channels=3,
                num_labels=num_classes,
                classifier_dropout_prob=dropout,
                **variant_kwargs,
            )
            self.model = SegformerForSemanticSegmentation(config)

        if in_channels != 3:
            first_embed = self._get_first_patch_embed()
            first_embed.proj = self._adapt_first_conv(
                first_embed.proj, in_channels, pretrained=pretrained
            )
            self.model.config.num_channels = in_channels

        if freeze_encoder:
            self.freeze_encoder()

    def _get_first_patch_embed(self) -> nn.Module:
        segformer = self.model.segformer
        if hasattr(segformer, "stages"):
            return segformer.stages[0].patch_embeddings
        return segformer.encoder.patch_embeddings[0]

    @staticmethod
    def _adapt_first_conv(
        old_conv: nn.Conv2d, in_channels: int, pretrained: bool
    ) -> nn.Conv2d:
        new_conv = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        if pretrained:
            with torch.no_grad():
                mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight.copy_(mean_weight.repeat(1, in_channels, 1, 1))
                if old_conv.bias is not None and new_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias)
        return new_conv

    def _encoder_modules(self) -> tuple[nn.Module, ...]:
        return (self.model.segformer,)

    def _decoder_modules(self) -> tuple[nn.Module, ...]:
        return (self.model.decode_head,)

    def freeze_encoder(self) -> None:
        """Freeze all encoder parameters so only the decode head is updated."""
        for module in self._encoder_modules():
            for param in module.parameters():
                param.requires_grad = False

    def unfreeze_encoder(self) -> None:
        """Unfreeze all encoder parameters for full fine-tuning."""
        for module in self._encoder_modules():
            for param in module.parameters():
                param.requires_grad = True

    def get_param_groups(
        self, encoder_lr: float, decoder_lr: float
    ) -> list[dict[str, Any]]:
        """Return optimizer parameter groups with differential learning rates."""
        encoder_params = [
            p
            for m in self._encoder_modules()
            for p in m.parameters()
            if p.requires_grad
        ]
        decoder_params = [
            p
            for m in self._decoder_modules()
            for p in m.parameters()
            if p.requires_grad
        ]
        groups: list[dict[str, Any]] = []
        if encoder_params:
            groups.append({"params": encoder_params, "lr": encoder_lr})
        if decoder_params:
            groups.append({"params": decoder_params, "lr": decoder_lr})
        return groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        logits = self.model(pixel_values=x).logits
        return F.interpolate(
            logits, size=input_size, mode="bilinear", align_corners=False
        )
