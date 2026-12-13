"""Compute binary mask statistics for reports."""

import numpy as np


def counts(prediction: np.ndarray, target: np.ndarray) -> dict[str, int]:
    """Count correctly and incorrectly classified pixels."""
    return {
        "tp": int(np.count_nonzero(prediction & target)),
        "fp": int(np.count_nonzero(prediction & ~target)),
        "fn": int(np.count_nonzero(~prediction & target)),
        "tn": int(np.count_nonzero(~prediction & ~target)),
    }


def scores_from_counts(c: dict[str, int]) -> dict[str, float]:
    """Score binary masks, with perfect overlap for two empty masks."""
    tp, fp, fn, tn = (c[k] for k in ("tp", "fp", "fn", "tn"))
    both_empty = float(fp == fn == 0)
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "precision": tp / (tp + fp) if tp + fp else both_empty,
        "recall": tp / (tp + fn) if tp + fn else both_empty,
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
    }


def summarize(rows: list[dict]) -> dict:
    """Report macro means and separately labeled pooled-pixel scores."""
    if not rows:
        raise ValueError("Cannot summarize an empty evaluation")
    per_image = [scores_from_counts(row) for row in rows]
    pooled = {key: sum(row[key] for row in rows) for key in ("tp", "fp", "fn", "tn")}
    micro = scores_from_counts(pooled)
    return {
        **{f"mean_{key}": sum(row[key] for row in per_image) / len(per_image) for key in micro},
        "micro": micro,
    }
