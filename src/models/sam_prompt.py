"""Ground-truth box prompts for zero-shot SAM evaluation."""

import numpy as np


def foreground_box(mask):
    """Return inclusive XYXY coordinates for a binary foreground mask."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ValueError("Cannot create a box prompt from an empty mask")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def prompt_box(target, clean):
    if clean:
        from scipy.ndimage import label

        labels, _ = label(target, structure=np.ones((3, 3)))
        keep = np.bincount(labels.ravel())[labels] > 1
        return foreground_box(target & keep)
    return foreground_box(target)
