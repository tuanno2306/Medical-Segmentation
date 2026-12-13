"""Translate newer SegFormer checkpoints to the pinned Transformers layout."""

import re

import torch


def convert_state_names(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Translate newer Transformers SegFormer names to the installed 4.x names."""
    converted = {}
    replacements = {
        ".layernorm_before.": ".layer_norm_1.",
        ".layernorm_after.": ".layer_norm_2.",
        ".attention.q_proj.": ".attention.self.query.",
        ".attention.k_proj.": ".attention.self.key.",
        ".attention.v_proj.": ".attention.self.value.",
        ".attention.o_proj.": ".attention.output.dense.",
        ".attention.sequence_reduction.sequence_reduction.": ".attention.self.sr.",
        ".attention.sequence_reduction.layer_norm.": ".attention.self.layer_norm.",
        ".mlp.fc1.": ".mlp.dense1.",
        ".mlp.fc2.": ".mlp.dense2.",
        ".decode_head.linear_projections.": ".decode_head.linear_c.",
    }
    for original, value in state.items():
        name = re.sub(
            r"segformer\.stages\.(\d+)\.patch_embeddings\.",
            r"segformer.encoder.patch_embeddings.\1.",
            original,
        )
        name = re.sub(
            r"segformer\.stages\.(\d+)\.blocks\.(\d+)\.", r"segformer.encoder.block.\1.\2.", name
        )
        name = re.sub(
            r"segformer\.stages\.(\d+)\.layer_norm\.", r"segformer.encoder.layer_norm.\1.", name
        )
        for old, new in replacements.items():
            name = name.replace(old, new)
        if name in converted:
            raise ValueError(f"Duplicate converted key: {name}")
        converted[name] = value
    return converted
