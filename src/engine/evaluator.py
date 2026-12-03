"""Score binary masks per image in manifest order."""

import torch
from torch.utils.data import DataLoader

from src.metrics.segmentation_metrics import segmentation_scores


def evaluate_dataset(model, dataset, device, batch_size, threshold):
    if not len(dataset):
        raise ValueError("Cannot evaluate an empty dataset")
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    scores, predictions = [], []
    with torch.inference_mode():
        for images, masks in loader:
            logits = model(images.to(device))
            dice, iou = segmentation_scores(logits, masks.to(device), threshold)
            predictions.extend((logits.sigmoid() >= threshold)[:, 0].cpu().numpy())
            for dice_score, iou_score in zip(dice.tolist(), iou.tolist()):
                scores.append({
                    "filename": dataset.filenames[len(scores)],
                    "dice": dice_score,
                    "iou": iou_score,
                })
            if len(scores) == len(dataset) or len(scores) % 20 == 0:
                print(f"Evaluated {len(scores)}/{len(dataset)} images", flush=True)

    return scores, predictions
