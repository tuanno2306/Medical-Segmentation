
import torch
import yaml

from src.models.unet import UNet
from src.datasets.build_dataloader import build_dataloaders
from src.engine.trainer import Trainer
from src.utils.seed import set_seed


def main():
    with open("configs/unet.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    config["output_dir"] = "outputs/runs/unet_full_metrics"

    set_seed(config["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_loader, val_loader, test_loader = build_dataloaders(
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"]
    )

    model = UNet(
        n_channels=config["model"]["in_channels"],
        n_classes=config["model"]["out_channels"],
        bilinear=config["model"]["bilinear"]
    ).to(device)

    print("Model parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )

    trainer.fit(epochs=config["training"]["epochs"])


if __name__ == "__main__":
    main()
