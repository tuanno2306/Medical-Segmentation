"""Score binary masks per image in manifest order."""

import torch
from torch.utils.data import DataLoader

from src.metrics.report_metrics import counts, scores_from_counts


def evaluate_dataset(model, dataset, device, batch_size, threshold):
    if not len(dataset):
        raise ValueError("Cannot evaluate an empty dataset")
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a threshold in [0, 1]")
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    scores, predictions = [], []
    with torch.inference_mode():
        for images, masks in loader:
            logits = model(images.to(device))
            if logits.shape != masks.shape or logits.ndim != 4 or logits.shape[1] != 1:
                raise ValueError("Expected matching (N, 1, H, W) logits and targets")
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite model output")
            bce = (
                torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, masks.to(device), reduction="none"
                )
                .flatten(1)
                .mean(1)
            )
            masks_binary = (logits.sigmoid() >= threshold)[:, 0].cpu().numpy()
            predictions.extend(masks_binary)
            for pred, target, loss in zip(
                masks_binary,
                masks[:, 0].numpy() >= 0.5,
                bce.tolist(),
                strict=True,
            ):
                confusion = counts(pred, target)
                scores.append(
                    {
                        "filename": dataset.filenames[len(scores)],
                        **scores_from_counts(confusion),
                        **confusion,
                        "bce": loss,
                    }
                )
            if len(scores) == len(dataset) or len(scores) % 20 == 0:
                print(f"Evaluated {len(scores)}/{len(dataset)} images", flush=True)

    return scores, predictions
