# Polyp segmentation on Kvasir-SEG

This project compares a U-Net trained from scratch with pretrained CNN encoders and Transformer-based segmentation models. Each model predicts a binary polyp mask from an RGB endoscopy image. The reference experiment is **U-Net from scratch with binary cross-entropy (BCE)**.

## Data and evaluation

Place the 1,000 paired images and masks under `data/raw/Kvasir-SEG/images/` and `data/raw/Kvasir-SEG/masks/`. The shared manifests contain 800 training, 100 validation and 100 test images. The split is by image. Patient-level independence has not been verified. [Dataset](https://datasets.simula.no/kvasir-seg/) | [EDA notebook](notebooks/01_eda.ipynb) | [Split manifests](data/splits/)

The BCE pipeline resizes images and masks to 256 x 256 and applies ImageNet normalization to RGB inputs. It uses nearest-neighbor interpolation for masks. The checkpoint with the highest mean validation Dice is evaluated on the test set. Predictions are thresholded at 0.5, then Dice and IoU are computed per image and averaged across the 100 images.

## Train and evaluate the baseline

Run these commands from the repository root. The baseline uses Adam, a learning rate of `1e-4`, batch size 4, 60 epochs and seed 42. The team used Kaggle for training and Weights & Biases to track training and validation curves in `BTL_DL_2026`. Append `--wandb` to the training command to enable tracking.

```sh
python -m pip install -r requirements.txt
python -m scripts.train --config configs/comparison.yaml --encoder scratch
python -m scripts.evaluate --checkpoint outputs/unet-scratch-bce-s42/best.pt --output-dir outputs/test-scratch-bce-s42
```

By default, evaluation writes beside the checkpoint under `evaluation/<checkpoint filename>/<split name>/`. Use `--output-dir` to select another directory. The evaluator writes per-image scores to `metrics.json` and visualizes the five lowest- and five highest-Dice cases in `examples.png`.

## Models

| Architecture | Encoder ID | Training configuration |
| --- | --- | --- |
| U-Net from scratch | `scratch` | `configs/comparison.yaml` |
| U-Net with pretrained encoder | `resnet34`, `resnet50`, `efficientnet-b0` | `configs/comparison.yaml` |
| TransUNet with a ResNet50 encoder | `transunet` | `configs/transunet_bce.yaml` (batch size 2) |
| SegFormer | `segformer-b0` through `segformer-b5` | `configs/comparison.yaml` |

Per-model commands, historical checkpoint formats and experiment settings are documented in the [comparison protocol](configs/README.md).

## Verified test results

| Model and loss | Selected epoch | Mean Dice | Mean IoU |
| --- | ---: | ---: | ---: |
| U-Net from scratch, BCE (baseline) | 54 | 0.8122 | 0.7236 |
| EfficientNet-B0 U-Net, BCE | 44 | 0.8913 | 0.8264 |

On the shared test split, the EfficientNet-B0 model scored 0.0791 higher in mean Dice and 0.1028 higher in mean IoU than the scratch baseline. [EfficientNet-B0 per-image scores](outputs/test-efficientnet-b0/metrics.json)

An earlier exploratory scratch run used BCE + Tversky (equal loss weights, Tversky alpha 0.3 and beta 0.7). Its epoch-59 checkpoint reached mean Dice 0.8139 and mean IoU 0.7223. The historical directory `outputs/test-unet/` contains that run. [BCE + Tversky per-image scores](outputs/test-unet/metrics.json)

## Zero-shot SAM on validation images

SAM ViT-B uses an inclusive bounding box derived from the annotated mask as its prompt. The optional cleaned prompt excludes isolated one-pixel foreground components using 8-neighbor connectivity. Scoring always uses the original annotation. This experiment measures segmentation given an annotated box. The automatic models above receive only the image.

Install the optional dependencies and place the [SAM ViT-B weights](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) in `outputs/checkpoints/`. From the repository root:

```sh
python -m pip install -r requirements-sam.txt
python -m scripts.preview_sam_prompt --clean-box
python -m scripts.evaluate_sam_sample --limit 3 --clean-box
python -m scripts.evaluate_sam_sample
python -m scripts.evaluate_sam_sample --clean-box
```

The last two commands evaluate all 100 images in `data/splits/val.txt`. Each run saves original-resolution masks and comparison panels, plus per-image and mean Dice and IoU scored at 256 x 256. The default output directory includes the prompt type, split and image count.

## Tests

From the repository root, run `python -m unittest discover -s tests -v`. The CPU suite checks the committed split manifests, dataset preprocessing, model output shapes, losses and metrics. It uses synthetic inputs and locally initialized model weights.
