import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.datasets.polyp_dataset import PolypDataset


class DatasetTest(unittest.TestCase):
    def test_committed_splits_are_disjoint(self):
        split_dir = Path(__file__).resolve().parents[1] / "data" / "splits"
        seen = set()
        for split, count in (("train", 800), ("val", 100), ("test", 100)):
            with self.subTest(split=split):
                names = (split_dir / f"{split}.txt").read_text().splitlines()
                ids = {Path(name).stem for name in names}
                self.assertEqual(len(names), count)
                self.assertEqual(len(ids), count)
                self.assertNotIn("", ids)
                self.assertEqual(ids & seen, set())
                seen.update(ids)

    def test_resize_normalization_and_mask_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            Image.new("RGB", (2, 1), (255, 0, 0)).save(root / "images/sample.png")
            mask = Image.new("L", (2, 1))
            mask.putdata([127, 128])
            mask.save(root / "masks/sample.png")
            manifest = root / "test.txt"
            manifest.write_text("sample.png")
            dataset = PolypDataset(root, manifest, (4, 2), [0.5] * 3, [0.5] * 3)
            image, target = dataset[0]

        expected_rgb = torch.tensor([1.0, -1.0, -1.0]).view(3, 1, 1).expand(3, 2, 4)
        torch.testing.assert_close(image, expected_rgb)
        expected_mask = torch.tensor([0.0, 0.0, 1.0, 1.0]).view(1, 1, 4).expand(1, 2, 4)
        torch.testing.assert_close(target, expected_mask)
