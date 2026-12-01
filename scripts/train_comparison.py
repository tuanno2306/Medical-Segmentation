import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src.datasets.build_comparison_dataloader import (
    build_comparison_dataloaders
)
from src.engine.comparison_trainer import ComparisonTrainer
from src.models.build_model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/resnet50_bce.yaml"
    )
    parser.add_argument(
        "--wandb",
        action="store_true"
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    set_seed(config["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    train_loader, val_loader, _ = build_comparison_dataloaders(
        data_dir=config["data_dir"],
        split_path=config["split_path"],
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        num_workers=config["workers"]
    )

    model_kwargs = {}

    if config["encoder"] == "transunet":
        model_kwargs = {
            "embed_dim": config.get("embed_dim", 384),
            "num_heads": config.get("num_heads", 6),
            "num_layers": config.get("num_layers", 6),
            "mlp_dim": config.get("mlp_dim", 1536),
            "dropout": config.get("dropout", 0.1),
        }

    model = build_model(
        encoder_id=config["encoder"],
        pretrained=config["pretrained"],
        **model_kwargs
    )

    print("Encoder:", config["encoder"])
    print("Pretrained weights:", config["pretrained_weights"])
    print("Train samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    )

    trainer = ComparisonTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        output_dir=output_dir,
        learning_rate=config["learning_rate"],
        threshold=config["threshold"]
    )

    wandb_run = None

    if args.wandb:
        import wandb

        wandb_run = wandb.init(
            entity=config["wandb_entity"],
            project=config["wandb_project"],
            name=config.get("wandb_run_name", config["encoder"]),
            config=config
        )

        with open(output_dir / "wandb_run_id.txt", "w", encoding="utf-8") as f:
            f.write(wandb_run.id)

    try:
        trainer.train(
            epochs=config["epochs"],
            wandb_run=wandb_run
        )
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()