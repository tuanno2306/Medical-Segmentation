import unittest
from importlib.util import find_spec

import numpy as np

from src.models.sam_prompt import prompt_box


class SamPromptTest(unittest.TestCase):
    def test_empty_mask_has_no_box(self):
        with self.assertRaisesRegex(ValueError, "empty mask"):
            prompt_box(np.zeros((4, 4), dtype=bool), clean=False)

    @unittest.skipUnless(find_spec("scipy"), "Clean prompts require scipy")
    def test_clean_box_preserves_diagonal_component_and_original_mask(self):
        mask = np.zeros((5, 7), dtype=bool)
        mask[[0, 2, 3], [0, 4, 5]] = True
        original = mask.copy()
        self.assertEqual(prompt_box(mask, clean=False), (0, 0, 5, 3))
        self.assertEqual(prompt_box(mask, clean=True), (4, 2, 5, 3))
        np.testing.assert_array_equal(mask, original)
