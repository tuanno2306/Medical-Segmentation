import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )

        probs = torch.sigmoid(logits)
        pt = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        loss = alpha_t * (1 - pt).pow(self.gamma) * bce
        return loss.mean()


class CombinedLoss(nn.Module):
    def __init__(self, bce_weight=0.5, focal_weight=0.5,
                 alpha=0.75, gamma=2.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight

        self.bce = nn.BCEWithLogitsLoss()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        focal_loss = self.focal(logits, targets)

        return (
            self.bce_weight * bce_loss
            + self.focal_weight * focal_loss
        )
