"""Training entrypoint for medical image segmentation models with W&B logging."""

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from dotenv import load_dotenv
from torch.utils.data import DataLoader

from scripts.evaluate import (
    _save_split_outputs,
    collect_image_mask_pairs,
    evaluate_external_dataset,
    resolve_external_dataset_dirs,
)
from src.datasets.polyp_dataset import PolypDataset
from src.datasets.split_dataset import split_image_mask_pairs
from src.datasets.transform import VALID_AUGMENTATIONS, SegmentationTransform
from src.engine.evaluator import Evaluator
from src.engine.losses import build_loss
from src.engine.trainer import Trainer
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.logger import WandbLogger
from src.utils.seed import set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train segmentation models with YAML configs and CLI overrides"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/segformer_b4_bce.yaml",
        help="Path to YAML configuration file",
    )

    # Model overrides
    parser.add_argument("--backbone", type=str, default=None, help="Override model backbone (e.g. nvidia/mit-b4)")
    parser.add_argument("--dropout", type=float, default=None, help="Override model dropout")

    # Data overrides
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--image-size", "--image_size", dest="image_size", type=int, default=None, help="Override input image size")
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=None, help="Override DataLoader num_workers")
    parser.add_argument("--seed", type=int, default=None, help="Override training random seed")
    parser.add_argument("--split-seed", "--split_seed", dest="split_seed", type=int, default=None, help="Override train/val/test split seed")
    parser.add_argument(
        "--augmentation",
        "--aug",
        dest="augmentation",
        type=str,
        choices=list(VALID_AUGMENTATIONS),
        default=None,
        help="Override training augmentation preset (none, basic, geometric, polyp_full)",
    )

    # Training overrides
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--encoder-lr", "--encoder_lr", dest="encoder_lr", type=float, default=None, help="Override encoder learning rate")
    parser.add_argument("--decoder-lr", "--decoder_lr", dest="decoder_lr", type=float, default=None, help="Override decoder learning rate")
    parser.add_argument("--weight-decay", "--weight_decay", dest="weight_decay", type=float, default=None, help="Override AdamW weight decay")
    parser.add_argument("--loss", type=str, default=None, help="Override loss function (bce, dice, bce_dice, focal)")
    parser.add_argument(
        "--scheduler",
        type=str,
        choices=["cosine", "cosine_warmup", "poly"],
        default=None,
        help="Override LR scheduler (cosine, cosine_warmup, poly)",
    )
    parser.add_argument("--warmup-epochs", "--warmup_epochs", dest="warmup_epochs", type=int, default=None, help="Override linear warmup epochs")
    parser.add_argument("--poly-power", "--poly_power", dest="poly_power", type=float, default=None, help="Override polynomial decay power")
    parser.add_argument(
        "--early-stopping-patience",
        "--early_stopping_patience",
        "--patience",
        dest="early_stopping_patience",
        type=int,
        default=None,
        help="Override early stopping patience (0 to disable)",
    )
    parser.add_argument("--grad-accum-steps", "--grad_accum_steps", dest="grad_accum_steps", type=int, default=None, help="Override gradient accumulation steps")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision (fp16)")
    parser.add_argument("--checkpoint-dir", "--checkpoint_dir", dest="checkpoint_dir", type=str, default=None, help="Override checkpoint directory")

    # W&B overrides
    parser.add_argument("--run-name", "--run_name", dest="run_name", type=str, default=None, help="Override W&B run name")
    parser.add_argument("--tags", nargs="+", default=None, help="Extra W&B tags to append to config tags")
    parser.add_argument("--log-images", "--log_images", dest="log_images", action="store_true", help="Enable W&B prediction overlay logging")
    parser.add_argument("--no-wandb", "--no_wandb", dest="no_wandb", action="store_true", help="Disable W&B logging")

    # External test evaluation (optional, runs automatically after training and logs to same W&B run)
    parser.add_argument("--eval-external", "--eval_external", dest="eval_external", action="store_true", help="Automatically evaluate best checkpoint on external dataset (default CVC-ClinicDB) and log to the same W&B run")
    parser.add_argument("--no-eval-external", "--no_eval_external", dest="no_eval_external", action="store_true", help="Disable external test evaluation even if enabled in YAML")
    return parser.parse_args(argv)


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply non-None CLI overrides onto loaded YAML config in place."""
    # Model
    if args.backbone is not None:
        cfg["model"]["backbone"] = args.backbone
    if args.dropout is not None:
        cfg["model"]["dropout"] = args.dropout

    # Data
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.image_size is not None:
        cfg["data"]["image_size"] = args.image_size
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.split_seed is not None:
        cfg["data"]["split_seed"] = args.split_seed
    elif "split_seed" not in cfg["data"]:
        cfg["data"]["split_seed"] = cfg["data"]["seed"]
    if args.seed is not None:
        cfg["data"]["seed"] = args.seed
    if args.augmentation is not None:
        cfg["data"]["augmentation"] = args.augmentation

    # Training
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.encoder_lr is not None:
        cfg["training"]["encoder_lr"] = args.encoder_lr
    if args.decoder_lr is not None:
        cfg["training"]["decoder_lr"] = args.decoder_lr
    if args.weight_decay is not None:
        cfg["training"]["weight_decay"] = args.weight_decay
    if args.loss is not None:
        cfg["training"]["loss"] = args.loss
    if args.scheduler is not None:
        cfg["training"]["scheduler"] = args.scheduler
    if args.warmup_epochs is not None:
        cfg["training"]["warmup_epochs"] = args.warmup_epochs
    if args.poly_power is not None:
        cfg["training"]["poly_power"] = args.poly_power
    if args.early_stopping_patience is not None:
        cfg["training"]["early_stopping_patience"] = args.early_stopping_patience
    if args.grad_accum_steps is not None:
        cfg["training"]["grad_accum_steps"] = args.grad_accum_steps
    if args.amp:
        cfg["training"]["use_amp"] = True
    if args.checkpoint_dir is not None:
        cfg["training"]["checkpoint_dir"] = args.checkpoint_dir
    elif args.run_name is not None:
        base_parent = Path(cfg["training"]["checkpoint_dir"]).parent
        cfg["training"]["checkpoint_dir"] = str(base_parent / args.run_name)

    # W&B
    if args.run_name is not None:
        cfg["wandb"]["run_name"] = args.run_name
    if args.tags is not None:
        existing_tags = list(cfg["wandb"].get("tags", []))
        cfg["wandb"]["tags"] = list(dict.fromkeys([*existing_tags, *args.tags]))
    if args.log_images:
        cfg["wandb"]["log_images"] = True
        if cfg["wandb"].get("log_image_every_n_epochs", 0) <= 0:
            cfg["wandb"]["log_image_every_n_epochs"] = 5
    if args.no_wandb:
        cfg["wandb"]["enabled"] = False

    # External test
    if args.eval_external:
        ext_cfg = dict(cfg.get("external_test") or {})
        ext_cfg["enabled"] = True
        cfg["external_test"] = ext_cfg
    if args.no_eval_external:
        ext_cfg = dict(cfg.get("external_test") or {})
        ext_cfg["enabled"] = False
        cfg["external_test"] = ext_cfg

    return cfg


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    train_cfg: dict[str, Any],
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build learning rate scheduler ('cosine', 'cosine_warmup', or 'poly')."""
    epochs = max(int(train_cfg["epochs"]), 1)
    sched_name = str(train_cfg.get("scheduler", "cosine")).strip().lower()
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0) or 0)
    poly_power = float(train_cfg.get("poly_power", 0.9))

    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if sched_name == "cosine_warmup":
        if warmup_epochs <= 0:
            warmup_epochs = 5
        effective_warmup = min(warmup_epochs, max(epochs - 1, 0))
        if effective_warmup == 0:
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=effective_warmup,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs - effective_warmup, 1)
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[effective_warmup],
        )

    if sched_name == "poly":
        effective_warmup = min(max(warmup_epochs, 0), max(epochs - 1, 0))
        if effective_warmup == 0:
            return torch.optim.lr_scheduler.PolynomialLR(
                optimizer, total_iters=epochs, power=poly_power
            )
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=effective_warmup,
        )
        poly = torch.optim.lr_scheduler.PolynomialLR(
            optimizer,
            total_iters=max(epochs - effective_warmup, 1),
            power=poly_power,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, poly],
            milestones=[effective_warmup],
        )

    raise ValueError(
        f"Unsupported scheduler '{sched_name}'. Choose from: cosine, cosine_warmup, poly."
    )


def main() -> None:
    load_dotenv()
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg = apply_cli_overrides(cfg, args)

    set_seed(cfg["data"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = split_image_mask_pairs(
        images_dir=cfg["data"]["images_dir"],
        masks_dir=cfg["data"]["masks_dir"],
        train_ratio=cfg["data"]["train_ratio"],
        val_ratio=cfg["data"]["val_ratio"],
        test_ratio=cfg["data"]["test_ratio"],
        seed=cfg["data"]["split_seed"],
    )

    image_size = cfg["data"]["image_size"]
    batch_size = cfg["data"]["batch_size"]
    num_workers = cfg["data"]["num_workers"]
    augmentation = cfg["data"].get("augmentation", "basic")

    train_ds = PolypDataset(
        splits["train"],
        transform=SegmentationTransform(
            image_size=image_size, is_train=True, augmentation=augmentation
        ),
    )
    val_ds = PolypDataset(
        splits["val"], transform=SegmentationTransform(image_size=image_size, is_train=False)
    )
    test_ds = PolypDataset(
        splits["test"], transform=SegmentationTransform(image_size=image_size, is_train=False)
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    model_cfg = cfg["model"]
    model = build_model(model_cfg).to(device)

    train_cfg = cfg["training"]
    param_groups = model.get_param_groups(
        encoder_lr=train_cfg["encoder_lr"],
        decoder_lr=train_cfg["decoder_lr"],
    )
    optimizer = torch.optim.AdamW(
        param_groups, weight_decay=train_cfg["weight_decay"]
    )
    scheduler = build_scheduler(optimizer, train_cfg)
    criterion = build_loss(
        loss_name=train_cfg.get("loss", "bce"),
        bce_weight=train_cfg.get("bce_weight", 0.5),
        dice_weight=train_cfg.get("dice_weight", 0.5),
        focal_alpha=train_cfg.get("focal_alpha", 0.25),
        focal_gamma=train_cfg.get("focal_gamma", 2.0),
    )

    wandb_cfg = cfg["wandb"]
    logger = WandbLogger(
        entity=wandb_cfg["entity"],
        project=wandb_cfg["project"],
        run_name=wandb_cfg["run_name"],
        config=cfg,
        tags=wandb_cfg.get("tags", []),
        enabled=wandb_cfg["enabled"],
    )

    try:
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scheduler=scheduler,
            logger=logger,
            checkpoint_dir=Path(train_cfg["checkpoint_dir"]),
            log_image_every_n_epochs=(
                wandb_cfg.get("log_image_every_n_epochs", 5)
                if wandb_cfg.get("log_images", True)
                else 0
            ),
            early_stopping_patience=train_cfg.get("early_stopping_patience"),
            grad_accum_steps=int(train_cfg.get("grad_accum_steps", 1)),
            use_amp=bool(train_cfg.get("use_amp", False)),
        )
        best_ckpt_path = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=train_cfg["epochs"],
        )

        load_checkpoint(best_ckpt_path, model, map_location=device)
        evaluator = Evaluator(model=model, criterion=criterion, device=device)
        test_metrics, test_samples = evaluator.evaluate(test_loader)

        logger.log_test_metrics(test_metrics)
        if test_samples is not None and wandb_cfg.get("log_images", True):
            imgs, msks, preds = test_samples
            logger.log_predictions(
                imgs, msks, preds, key="plots/test_predictions"
            )

        print("Test metrics:", {k: round(v, 4) for k, v in test_metrics.items()})

        ext_cfg = cfg.get("external_test") or {}
        if ext_cfg.get("enabled", False):
            ext_images_dir, ext_masks_dir = resolve_external_dataset_dirs(
                images_dir=ext_cfg.get("images_dir"),
                masks_dir=ext_cfg.get("masks_dir"),
                hf_dataset=ext_cfg.get("hf_dataset", "berkaytrhn/cvc-clinicdb"),
                hf_subdir=ext_cfg.get("hf_subdir", "CVC-ClinicDB"),
                images_subdir=ext_cfg.get("images_subdir", "Original"),
                masks_subdir=ext_cfg.get("masks_subdir", "Ground Truth"),
                download_dir=ext_cfg.get("download_dir", "data/external/cvc_clinicdb"),
            )
            ext_pairs = collect_image_mask_pairs(ext_images_dir, ext_masks_dir)
            ext_out_dir = Path(
                ext_cfg.get("output_dir")
                or (Path(train_cfg["checkpoint_dir"]) / "external_test")
            )
            save_samples = int(ext_cfg.get("save_samples", 8))
            samples_dir = ext_out_dir / "samples" if save_samples > 0 else None

            print(
                f"\n--- Running External Test ({ext_cfg.get('hf_dataset', ext_images_dir.name)}): "
                f"{len(ext_pairs)} images ---"
            )
            ext_summary, ext_rows = evaluate_external_dataset(
                model=model,
                criterion=criterion,
                pairs=ext_pairs,
                image_size=image_size,
                batch_size=int(ext_cfg.get("batch_size", max(batch_size, 16))),
                num_workers=num_workers,
                device=device,
                threshold=float(ext_cfg.get("threshold", 0.5)),
                save_samples=save_samples,
                samples_dir=samples_dir,
            )
            ext_summary["checkpoint"] = str(best_ckpt_path)
            ext_summary["images_dir"] = str(ext_images_dir)
            ext_summary["masks_dir"] = str(ext_masks_dir)
            _save_split_outputs(
                "External Test (CVC-ClinicDB)",
                ext_summary,
                ext_rows,
                ext_out_dir,
                samples_dir,
            )

            ext_wandb_payload = {
                **{f"external_test/{k}": v for k, v in ext_summary["dataset_level"].items()},
                **{f"external_test_macro/{k}": v for k, v in ext_summary["per_image"].items()},
            }
            logger.log_summary_metrics(ext_wandb_payload)
    finally:
        logger.finish()


if __name__ == "__main__":
    main()
