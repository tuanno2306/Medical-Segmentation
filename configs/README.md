# Kvasir-SEG comparison protocol

Run commands from the repository root. The training script reads `configs/comparison.yaml` by default. Explicit command-line options override the file. Each new run saves its resolved settings in `config.yaml`. Use the unmodified settings for reported runs.

| Encoder ID | Owner | Initialization |
| --- | --- | --- |
| `scratch` | Team baseline | Existing U-Net, random weights, 64 base channels |
| `resnet34` | Tuan | ImageNet-1K encoder |
| `resnet50` | Hieu | ImageNet-1K encoder |
| `efficientnet-b0` | Dung | ImageNet-1K encoder |

All four CNN models are registered in `src.models.build_model`. ResNet34 uses four skip-connected decoder blocks followed by full-resolution refinement. ResNet50 uses torchvision IMAGENET1K_V2 and the original RGB input as its final decoder skip. Initialize the decoder from scratch and fine-tune every layer from epoch one. Record the exact encoder weights used. EfficientNet-B2 is an optional additional run.

## Training and scoring

- Use the committed train, validation and test manifests (800/100/100). Shuffle train only. Use no augmentation.
- Resize RGB images to the configured square size with bilinear interpolation, divide by 255, then apply the RGB means and standard deviations from the YAML config. Resize masks with nearest-neighbor interpolation and label pixels >= 128 as foreground.
- Train in FP32 with Adam, constant learning rate and no early stopping. Use mean BCEWithLogitsLoss with equal pixel weights on a single output logit per pixel.
- Select the earliest epoch with the highest validation mean Dice. Evaluate its checkpoint with the shared script. Apply sigmoid and the configured threshold, then average per-image Dice and IoU on the resized test masks.
- Log the reported runs to the configured W&B team and project using `--wandb`. Each run saves the resolved config, best checkpoint and final checkpoint in its own output directory.

## Scratch baseline

```sh
python -m scripts.train --config configs/comparison.yaml --encoder scratch --wandb
python -m scripts.evaluate --checkpoint outputs/unet-scratch-bce-s42/best.pt --output-dir outputs/test-scratch-bce-s42
```

For pretrained runs, use the corresponding encoder ID after its implementation is registered and give each evaluation its own output directory. Retrain the scratch model from initialization for the BCE comparison.

## ResNet34 U-Net

The architecture comes from branch `tuan1` (commit `528f9ba`). The shared comparison uses ImageNet-1K V1 weights, bilinear upsampling, zero dropout and full encoder fine-tuning.

```sh
python -m scripts.train --config configs/comparison.yaml --encoder resnet34 --wandb
python -m scripts.evaluate --checkpoint outputs/unet-resnet34-bce-s42/best.pt --output-dir outputs/test-resnet34
```

These commands use the committed split manifests. The original branch generates splits at runtime and includes experiments with other dropout, learning rate and early stopping settings. Record the actual split used by each historical run before comparing its test scores.

## ResNet50 U-Net

```sh
python -m scripts.train --config configs/comparison.yaml --encoder resnet50 --wandb
python -m scripts.evaluate --checkpoint outputs/unet-resnet50-bce-s42/best.pt --output-dir outputs/test-resnet50
```

For the original ResNet50 BCE run on branch `hiu` (commit `26f80b8`), use its best.pth and saved configuration:

```sh
python -m scripts.evaluate --checkpoint path/to/best.pth --legacy-config configs/legacy/resnet50_bce.yaml --output-dir outputs/test-resnet50-legacy
```

Both commands use the shared test manifest and Pillow preprocessing. The historical evaluator resized images and masks with OpenCV, so its reported scores can differ.

## TransUNet

This run uses a ResNet50 encoder with ImageNet-1K V2 initialization, a six-layer Transformer bottleneck and a batch size of two. The original architecture and run settings come from commit `26f80b8` on branch `hiu`.

```sh
python -m scripts.train --config configs/transunet_bce.yaml --wandb
python -m scripts.evaluate --checkpoint outputs/unet-transunet-bce-s42/best.pt --output-dir outputs/test-transunet
```

Use `--legacy-config configs/legacy/transunet_bce.yaml` when evaluating the original run's checkpoint with the shared evaluator.

## SegFormer B0 through B5

Use `configs/comparison.yaml` and set `encoder` to `segformer-b0` through `segformer-b5`, or override the field on the command line. Each variant uses the matching NVIDIA MiT encoder, the shared BCE protocol and the committed split manifests. The first pretrained training run requires access to the Hugging Face weights or an existing local cache. New checkpoints include the resolved Hugging Face architecture so evaluation can rebuild the model offline.

```sh
python -m scripts.train --config configs/comparison.yaml --encoder segformer-b4 --wandb
python -m scripts.evaluate --checkpoint outputs/segformer-b4-bce-s42/best.pt --output-dir outputs/test-segformer-b4
```

The original implementation comes from `tuan1` at `528f9ba`. Historical runs may use different splits, losses or early stopping.
