# Reproduce the report experiments

Update rules. When experiment commands, result formats or dataset rules change, update this
playbook and the corresponding automated tests.

| Version | Date | What changed | Requested by |
| --- | --- | --- | --- |
| 2 | 2026-12-13 | Align model comparisons with main and verify split IDs | Dung |
| 1 | 2026-12-12 | Unified training and evaluation for the report | Dung |

Use Python 3.11 and install requirements.txt. Install requirements-sam.txt for SAM.
Use the committed manifests in data/splits and supply Kvasir-SEG under data/raw/Kvasir-SEG.
Set W&B credentials through the environment or Kaggle Secrets if using --wandb.
Install requirements-dev.txt before running the CPU tests.

## Shared comparison

Run python -m scripts.package_kaggle from the root after setting up the data.
Attach the extracted private dataset to notebooks/02_kaggle.ipynb. Each version
trains one model and evaluates best.pt. It writes the model, config, local epoch
history and test metrics to the run directory under /kaggle/working.
Select the highest macro validation Dice, breaking ties in favor of the first epoch.
Use test scores only for final evaluation.

The old B4 checkpoint reached micro Dice 0.9387 on its own test split. Its original
training set contains 84 of the main test images. Exclude this checkpoint from the
comparison. The replacement B4 and ResNet34 runs used the shared preset and
verified manifests. Their best epochs were 28 and 19, respectively.
The older hiu split matches
the main IDs, but training used a different resize implementation. Retrain ResNet50
and TransUNet to match the full protocol.

Use scripts.summarize_results with one metrics.json per model. After independently
checking provenance, --allow-legacy-baselines admits the two earlier scratch and
EfficientNet-B0 runs. The CSV labels their training splits as unverified. Re-evaluate
their checkpoints with the current evaluator first to obtain per-image counts.

## Model and loss comparisons

Use configs/comparison.yaml with --encoder scratch, resnet34, resnet50 or efficientnet-b0.
Use configs/transunet_bce.yaml for TransUNet and configs/segformer_b4.yaml for B4.
Enable W&B with --wandb. Local history.jsonl records the same epoch metrics.

```powershell
python -m scripts.train --config configs/segformer_b4.yaml --loss bce_dice --run-name b4-bce-dice
python -m scripts.evaluate --checkpoint outputs/b4-bce-dice/best.pt --save-masks
```

For the loss table, valid options are bce, bce_dice, dice, focal, tversky, focal_tversky
and focal_dice. Supply original alpha/beta for Tversky, original power for Focal Tversky,
and original focal weight if different from 0.5 for Focal + Dice. Do not assume these
defaults are verified historical values. Use a distinct run name for each trial.
The old baseline bce_tversky also remains available.

## Hyperparameter search

The six YAMLs in configs/grid reproduce the selected parameter values from the
three stages with the remaining settings inherited from main. The GS1 names refer
to the historical ranking. Rank new runs by validation Dice. To run any
other trial, record the full YAML for the run and use the corresponding CLI options.
GS1 sets --encoder-lr and --decoder-lr. GS2 sets --weight-decay and --dropout.
GS3 sets --batch-size, --scheduler and --warmup-epochs. The six reported extrema do
not specify every parameter of the original 24 trials. Keep the validation metric
used for selection and the test results recorded separately.

## External data and augmentation

Train with configs/aug_geometric.yaml or configs/aug_polyp_full.yaml. Both use
a fixed learning rate of 0.00006 with Adam. Use the GS1 preset with two rates of
0.00006 as the no-augmentation control. These are new controlled runs.

```powershell
python -m scripts.train --config configs/aug_geometric.yaml
python -m scripts.evaluate --checkpoint outputs/aug-geometric/best.pt --external-images data/external/CVC-ClinicDB/Original --external-masks "data/external/CVC-ClinicDB/Ground Truth" --batch-size 16
```

The evaluator matches unique stems across both folders. It exports macro means, a
separate micro object, BCE averaged over images, and per-image metrics. The same
checkpoint can be evaluated on the internal test set by omitting the external paths.

## SAM and report figures

Run python -m scripts.evaluate_sam_sample twice on data/splits/val.txt, with and
without --clean-box. Both conditions use the original labels for scoring.
Use --save-masks in the evaluator and pass the output directories to render_report_errors.

```powershell
python -m scripts.render_report_errors --data-dir data/raw/Kvasir-SEG --run B4 path/to/evaluation --case cju7aez2x1jtj0871ztezs3oi.jpg --case cjyzjzssvd8pq0838f4nolj5l.jpg --show-mask --output outputs/report/figure4.png
```

For paired plots, repeat --run LABEL DIR with the evaluations for each model
and use the same case IDs. Validation curves come from history.jsonl or W&B.
For diagnostic inference
with the historical B4 checkpoint, use --legacy-config configs/legacy/segformer_b4.yaml.
Its evaluation is flagged as incompatible with the comparison table.
