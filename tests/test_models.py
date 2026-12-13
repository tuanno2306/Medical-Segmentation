import unittest
from pathlib import Path

import torch
import yaml

from src.models import build_model


class ModelTest(unittest.TestCase):
    @torch.inference_mode()
    def test_all_experiment_models_return_full_resolution_logits(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        shared = yaml.safe_load((configs / "comparison.yaml").read_text())
        transunet = yaml.safe_load((configs / "transunet_bce.yaml").read_text())
        encoders = ["scratch", "efficientnet-b0", "resnet34", "resnet50", "transunet"]
        encoders.extend(f"segformer-b{i}" for i in range(6))
        image = torch.zeros(1, 3, 64, 96)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        for encoder in encoders:
            with self.subTest(encoder=encoder):
                config = transunet if encoder == "transunet" else dict(shared, encoder=encoder)
                model = build_model(config, pretrained=False).eval()
                logits = model(image)
                self.assertEqual(tuple(logits.shape), (1, 1, 64, 96))
                self.assertTrue(torch.isfinite(logits).all())
                if encoder.startswith("segformer-"):
                    self.assertEqual(
                        model.backbone_name, encoder.replace("segformer-", "nvidia/mit-")
                    )
                del model
