"""Merge shared settings, experiment YAML and command-line overrides."""

import argparse
import json
import math
from pathlib import Path

import yaml

from src.datasets.augmentation import PRESETS
from src.engine.losses import LOSS_NAMES

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
ENCODERS = (
    "scratch",
    "resnet34",
    "resnet50",
    "efficientnet-b0",
    "transunet",
    *(f"segformer-b{i}" for i in range(6)),
)


def validate_defaults(parser: argparse.ArgumentParser, defaults: dict) -> None:
    """Apply argparse choices and types to YAML, which set_defaults otherwise bypasses."""
    actions = {action.dest: action for action in parser._actions}
    unknown = defaults.keys() - actions.keys()
    if unknown:
        parser.error(f"Unknown configuration keys: {sorted(unknown)}")
    for key, value in defaults.items():
        action = actions[key]
        if value is None:
            if key not in {
                "early_stopping_patience",
                "encoder_lr",
                "decoder_lr",
                "alpha",
                "beta",
                "tversky_power",
                "output_dir",
                "run_name",
            }:
                parser.error(f"Missing value for {key}")
            continue
        if action.choices and value not in action.choices:
            parser.error(f"Invalid {key}: {value!r}. Choose from {action.choices}")
        if type(action.default) is bool and type(value) is not bool:
            parser.error(f"{key} must be a boolean")
        if action.type is None and action.nargs != 0 and not isinstance(value, str):
            parser.error(f"{key} must be a string")
        if action.type in (int, float):
            values = value if action.nargs else [value]
            if not isinstance(values, list) or len(values) != (action.nargs or 1):
                parser.error(f"Invalid number of values for {key}")
            for item in values:
                if type(item) not in (int, float) or not math.isfinite(item):
                    parser.error(f"{key} must contain finite numbers")
                if action.type is int and type(item) is not int:
                    parser.error(f"{key} must be an integer")
        elif action.type is Path and not isinstance(value, str):
            parser.error(f"{key} must be a path")


def build_parser() -> tuple[argparse.ArgumentParser, Path]:
    config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_parser.add_argument("--config", type=Path, default=Path("configs/comparison.yaml"))
    config_parser.add_argument("--encoder", choices=ENCODERS)
    config_parser.add_argument("--learning-rate", type=float)
    config_parser.add_argument("--encoder-lr", type=float)
    config_parser.add_argument("--decoder-lr", type=float)
    config_args, _ = config_parser.parse_known_args()
    config_path = config_args.config
    # Support notebook commands that still reference the two renamed presets.
    if not config_path.exists() and config_path.resolve() in (
        CONFIG_DIR / "comparison.json",
        CONFIG_DIR / "transunet_bce.json",
    ):
        config_path = config_path.with_suffix(".yaml")
    contents = config_path.read_text(encoding="utf-8")
    defaults = (
        json.loads(contents) if config_path.suffix.lower() == ".json" else yaml.safe_load(contents)
    )
    if not isinstance(defaults, dict):
        config_parser.error("The training config must contain a mapping of options")
    shared = yaml.safe_load((CONFIG_DIR / "comparison.yaml").read_text(encoding="utf-8"))
    encoder = config_args.encoder or defaults.get("encoder")
    if encoder == "transunet":
        shared.update(
            yaml.safe_load((CONFIG_DIR / "transunet_bce.yaml").read_text(encoding="utf-8"))
        )
        if config_path.resolve() == (CONFIG_DIR / "comparison.yaml").resolve():
            defaults = {}
    elif config_path.resolve() == CONFIG_DIR / "transunet_bce.yaml":
        defaults = {}
    defaults = {**shared, **defaults}
    parser = argparse.ArgumentParser(
        description="Train a segmentation model on Kvasir-SEG",
        parents=[config_parser],
        allow_abbrev=False,
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--base-channels", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--loss", choices=LOSS_NAMES)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--bce-weight", type=float, default=0.5)
    parser.add_argument("--augmentation", choices=PRESETS, default="none")
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    parser.add_argument("--scheduler", choices=("none", "cosine", "poly"), default="none")
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-weight", type=float, default=0.5)
    parser.add_argument("--tversky-power", type=float)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--rgb-mean", type=float, nargs=3)
    parser.add_argument("--rgb-std", type=float, nargs=3)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--adam-betas", type=float, nargs=2)
    parser.add_argument("--adam-eps", type=float)
    for option in ("embed-dim", "num-heads", "num-layers", "mlp-dim"):
        parser.add_argument("--" + option, type=int, default=argparse.SUPPRESS)
    # Generated checkpoint metadata is never a user-configurable training option.
    for key in ("config", "split_sha256", "split_hash_format", "segformer_config"):
        defaults.pop(key, None)
    for key in ("freeze_encoder", "bilinear"):
        if key in defaults:
            if not isinstance(defaults[key], bool):
                parser.error(f"{key} must be a boolean")
            parser.set_defaults(**{key: defaults.pop(key)})
    validate_defaults(parser, defaults)
    if config_args.learning_rate is not None:
        defaults.pop("encoder_lr", None)
        defaults.pop("decoder_lr", None)
        if config_args.encoder_lr is not None or config_args.decoder_lr is not None:
            parser.error("Choose a global learning rate or a pair of group rates")
    parser.set_defaults(**defaults)
    return parser, config_path


def parse_args() -> argparse.Namespace:
    """Resolve defaults and validate user-supplied training options."""
    parser, config_path = build_parser()
    args = parser.parse_args()
    args.config = config_path
    if args.encoder_lr is not None and args.decoder_lr is not None:
        if min(args.encoder_lr, args.decoder_lr) <= 0:
            parser.error("Group learning rates must be positive")
        if not (args.encoder.startswith("segformer-") or args.encoder == "resnet34"):
            parser.error("This encoder does not support group learning rates")
    if not all(math.isfinite(value) for value in vars(args).values() if isinstance(value, float)):
        parser.error("Training options must be finite")
    if not all(math.isfinite(v) for v in (*args.rgb_mean, *args.rgb_std, *args.adam_betas)):
        parser.error("Normalization and Adam parameters must be finite")
    if min(args.rgb_std) <= 0 or any(not 0 <= b < 1 for b in args.adam_betas):
        parser.error("Invalid normalization or Adam betas")
    if args.encoder == "scratch":
        args.pretrained = False
    if args.run_name is None:
        model_name = (
            args.encoder if args.encoder.startswith("segformer-") else f"unet-{args.encoder}"
        )
        args.run_name = f"{model_name}-{args.loss}-s{args.seed}"
    if args.output_dir is None:
        args.output_dir = Path("outputs") / args.run_name
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.image_size < 16
        or args.base_channels < 1
        or args.workers < 0
        or args.learning_rate <= 0
    ):
        parser.error("Check epochs, batch size, channels, learning rate, image size and workers")

    if not 0 <= args.threshold <= 1 or not 0 <= args.dropout < 1:
        parser.error("Expected threshold in [0, 1] and dropout in [0, 1)")
    if any(not 0 <= value <= 1 for value in (args.bce_weight, args.focal_weight, args.focal_alpha)):
        parser.error("Loss weights and focal alpha must be in [0, 1]")
    if args.weight_decay < 0 or args.focal_gamma < 0 or args.adam_eps <= 0:
        parser.error("Check weight decay, focal gamma and Adam epsilon")
    if not 0 <= args.warmup_epochs < args.epochs or (
        args.scheduler == "none" and args.warmup_epochs
    ):
        parser.error("Warmup needs a scheduler and must be shorter than the run")
    if (args.encoder_lr is None) != (args.decoder_lr is None):
        parser.error("Specify both group learning rates")
    if args.loss in ("tversky", "focal_tversky"):
        if args.alpha is None or args.beta is None:
            parser.error("Tversky requires --alpha and --beta")
        if args.loss == "focal_tversky" and args.tversky_power is None:
            parser.error("Focal Tversky requires --tversky-power")
    if args.early_stopping_patience is not None and args.early_stopping_patience < 1:
        parser.error("early stopping patience must be positive")
    if args.encoder == "transunet" and (
        min(args.embed_dim, args.num_heads, args.num_layers, args.mlp_dim) < 1
        or args.embed_dim % args.num_heads
    ):
        parser.error("Use positive Transformer dimensions with embed_dim divisible by num_heads")
    return args


def loss_options(args: argparse.Namespace) -> dict[str, float]:
    """Return only parameters used by the selected loss."""
    options = {}
    if args.loss in ("bce_tversky", "tversky", "focal_tversky"):
        options.update(
            alpha=0.3 if args.alpha is None else args.alpha,
            beta=0.7 if args.beta is None else args.beta,
        )
    for key, losses in (
        ("bce_weight", ("bce_tversky", "bce_dice")),
        ("focal_alpha", ("focal", "focal_dice")),
        ("focal_gamma", ("focal", "focal_dice")),
        ("focal_weight", ("focal_dice",)),
        ("tversky_power", ("focal_tversky",)),
    ):
        if args.loss in losses:
            options[key] = getattr(args, key)
    return options
