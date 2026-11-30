import torch


@torch.no_grad()
def batch_segmentation_metrics(logits, masks, threshold=0.5, eps=1e-7):
    predictions = torch.sigmoid(logits) >= threshold
    targets = masks >= 0.5

    predictions = predictions.flatten(1)
    targets = targets.flatten(1)

    tp = (predictions & targets).sum(dim=1).float()
    fp = (predictions & ~targets).sum(dim=1).float()
    fn = (~predictions & targets).sum(dim=1).float()
    tn = (~predictions & ~targets).sum(dim=1).float()

    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)

    precision = torch.where(
        tp + fp > 0,
        tp / (tp + fp).clamp_min(eps),
        torch.ones_like(tp)
    )

    recall = torch.where(
        tp + fn > 0,
        tp / (tp + fn).clamp_min(eps),
        torch.ones_like(tp)
    )

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }