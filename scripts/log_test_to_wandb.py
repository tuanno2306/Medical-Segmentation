
import json
from pathlib import Path

import yaml
import wandb


def main():
    config_path = Path("configs/resnet50_bce.yaml")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_dir = Path(config["output_dir"])

    with open(output_dir / "test_results.json", "r", encoding="utf-8") as f:
        test_results = json.load(f)

    run_id_path = output_dir / "wandb_run_id.txt"

    if run_id_path.exists():
        run_id = run_id_path.read_text(encoding="utf-8").strip()
    else:
        run_id = "s7tk7g4p"

    run = wandb.init(
        entity=config["wandb_entity"],
        project=config["wandb_project"],
        id=run_id,
        resume="must"
    )

    run.log(test_results, step=config["epochs"] + 1)

    print("Logged test metrics to W&B:")
    for key, value in test_results.items():
        print(f"{key}: {value}")

    run.finish()


if __name__ == "__main__":
    main()
