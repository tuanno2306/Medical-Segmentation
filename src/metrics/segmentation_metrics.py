import torch


class SegmentationMetrics:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    @torch.no_grad()
    def update(self, logits, targets):
        probs = torch.sigmoid(logits)
        predictions = (probs > self.threshold)
        targets = (targets > 0.5)

        self.tp += (predictions & targets).sum().item()
        self.fp += (predictions & ~targets).sum().item()
        self.fn += (~predictions & targets).sum().item()
        self.tn += (~predictions & ~targets).sum().item()

    def compute(self, eps=1e-7):
        dice = (2 * self.tp + eps) / (
            2 * self.tp + self.fp + self.fn + eps
        )

        iou = (self.tp + eps) / (
            self.tp + self.fp + self.fn + eps
        )

        precision = (self.tp + eps) / (
            self.tp + self.fp + eps
        )

        recall = (self.tp + eps) / (
            self.tp + self.fn + eps
        )

        return {
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall
        }


def dice_score(logits, targets, threshold=0.5, eps=1e-7):
    metrics = SegmentationMetrics(threshold)
    metrics.update(logits, targets)
    return torch.tensor(metrics.compute(eps)["dice"])


def iou_score(logits, targets, threshold=0.5, eps=1e-7):
    metrics = SegmentationMetrics(threshold)
    metrics.update(logits, targets)
    return torch.tensor(metrics.compute(eps)["iou"])