# Polyp segmentation on Kvasir-SEG

This project compares six models for pixel-level polyp segmentation in RGB endoscopy
images. Each model predicts a binary mask, with 1 for polyp and 0 for background.
The baseline is U-Net trained from scratch with binary cross-entropy (BCE).
The comparison covers pretrained CNN encoders and Transformer models. The report
also studies loss functions, hyperparameter tuning, augmentation, external evaluation
on CVC-ClinicDB, and zero-shot SAM with box prompts.

## Setup

1. Obtain the source code and open a terminal in the repository root. Create a Python 3.11 environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux.
2. Install the dependencies with `python -m pip install -r requirements.txt`. Use a CUDA-enabled PyTorch installation for GPU training.
3. Download [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) and extract it so the paired files are in `data/raw/Kvasir-SEG/images/` and `data/raw/Kvasir-SEG/masks/`. Keep the original filenames. The committed [split manifests](data/splits/) define 800 training, 100 validation, and 100 test images.

## Train and evaluate

Run the baseline from the repository root:

```sh
python -m scripts.train --config configs/comparison.yaml --encoder scratch
python -m scripts.evaluate --checkpoint outputs/unet-scratch-bce-s42/best.pt
```

Training saves the resolved configuration, epoch metrics, and checkpoints under
`outputs/<run-name>/`. The best checkpoint is selected by mean validation Dice.
Add `--wandb` to track a run in Weights & Biases, or read `history.jsonl` locally.

| Model | Training options |
| --- | --- |
| U-Net from scratch | `--config configs/comparison.yaml --encoder scratch` |
| U-Net with ResNet34, ResNet50, or EfficientNet-B0 | Same config with `--encoder resnet34`, `resnet50`, or `efficientnet-b0` |
| TransUNet | `--config configs/transunet_bce.yaml` |
| SegFormer-B4 | `--config configs/segformer_b4.yaml` |

For another model, pass its saved `best.pt` to the same evaluator. The shared
pipeline works at 256 × 256 and uses a prediction threshold of 0.5 for the report
settings. Evaluation exports `metrics.json`, `per_image_metrics.csv`, and
`examples.png` under `evaluation/<checkpoint filename>/<split name>/` beside
the checkpoint. It reports per-image averages and pooled pixel metrics separately.
Use `--output-dir` to choose another location and `--save-masks` to export masks.
For a checkpoint from a previous run that lacks an embedded config, supply its
matching evaluation YAML with `--legacy-config`.

## Reproduce the architecture comparison

The six models share the [main protocol](configs/README.md). Validation and test
use per-image means (macro). TransUNet uses batch size 2, the other models use 4.
These four BCE runs were evaluated on the same 100 test images.

| Model | Dice | IoU |
| --- | ---: | ---: |
| U-Net from scratch + BCE | 0.8122 | 0.7236 |
| EfficientNet-B0 U-Net + BCE | 0.8913 | 0.8264 |
| ResNet34 U-Net + BCE | 0.8789 | 0.8117 |
| SegFormer-B4 + BCE | 0.9223 | 0.8686 |

The ResNet34 and SegFormer-B4 checkpoints (epochs 19 and 28) include verified
split fingerprints. The two older checkpoints lack training split fingerprints.
The archived `outputs/test-unet/` results use BCE + Tversky and belong to a
separate experiment. See the [playbook](docs/playbooks/experiments.md) for
the remaining differences in the ResNet50 and TransUNet runs.

Run the evaluator on each best checkpoint. Pass its JSON outputs to the table builder.
It checks the test IDs, training split fingerprints and comparison settings.

```sh
python -m scripts.summarize_results outputs/unet-resnet34-bce-s42/evaluation/best.pt/test/metrics.json outputs/segformer-b4-bce-s42/evaluation/best.pt/test/metrics.json
python -m scripts.predict --checkpoint outputs/unet-scratch-bce-s42/best.pt --image path/to/image.jpg
```

The CSV goes to `outputs/architecture_comparison.csv`. Single-image prediction
saves an original-size binary mask and overlay under `outputs/predictions/`.
See the [experiment playbook](docs/playbooks/experiments.md) for legacy weights,
loss comparisons, tuning, augmentation, external evaluation and figure generation.

## Optional zero-shot SAM evaluation

Install the SAM dependencies with `python -m pip install -r requirements-sam.txt`
(requires Git). Save the [SAM ViT-B checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)
as `outputs/checkpoints/sam_vit_b_01ec64.pth`.

```sh
python -m scripts.evaluate_sam_sample
python -m scripts.evaluate_sam_sample --clean-box
```

Both commands evaluate the 100 validation images using boxes derived from the
ground-truth masks. Filtering isolated pixels before building the box improved
the reported validation Dice from 0.8243 to 0.8900. Both runs score against the
original ground truth.

## Run the tests

```sh
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```
