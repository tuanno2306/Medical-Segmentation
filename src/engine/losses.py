import torch
import torch.nn as nn


class BCETverskyLoss(nn.Module):
    """Weighted BCE and soft Tversky loss, averaged over images.

    Alpha weights false positives; beta weights false negatives. Inputs are
    logits and binary targets with shape (N, 1, H, W).
    """

    def __init__(self, alpha=0.3, beta=0.7, bce_weight=0.5, smooth=1e-6):
        super().__init__()
        if alpha < 0 or beta < 0 or alpha + beta == 0:
            raise ValueError("alpha and beta must be nonnegative and not both zero")
        if not 0 <= bce_weight <= 1 or smooth <= 0:
            raise ValueError("bce_weight must be in [0, 1] and smooth must be positive")
        self.alpha = alpha
        self.beta = beta
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        if logits.shape != targets.shape or logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError("logits and targets must have identical (N, 1, H, W) shapes")
        probabilities = torch.sigmoid(logits)
        dims = (1, 2, 3)
        true_positive = (probabilities * targets).sum(dim=dims)
        false_positive = (probabilities * (1 - targets)).sum(dim=dims)
        false_negative = ((1 - probabilities) * targets).sum(dim=dims)
        tversky = (true_positive + self.smooth) / (
            true_positive + self.alpha * false_positive + self.beta * false_negative + self.smooth
        )
        return (
            self.bce_weight * self.bce(logits, targets)
            + (1 - self.bce_weight) * (1 - tversky).mean()
        )


REPORT_LOSSES = (
    "bce",
    "bce_dice",
    "dice",
    "focal",
    "tversky",
    "focal_tversky",
    "focal_dice",
)
LOSS_NAMES = (*REPORT_LOSSES, "bce_tversky")


class ReportLoss(nn.Module):
    """Compute an overlap loss, focal loss, or a weighted combination."""

    def __init__(self, name: str, options: dict[str, float]) -> None:
        super().__init__()
        self.name = name
        self.options = options

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return loss for binary targets and logits of shape (N, 1, H, W)."""
        p = logits.float().sigmoid()
        tp = (p * targets).flatten(1).sum(1)
        fp = (p * (1 - targets)).flatten(1).sum(1)
        fn = ((1 - p) * targets).flatten(1).sum(1)
        smooth = self.options.get("smooth", 1e-6)
        dice = (1 - (2 * tp + smooth) / (2 * tp + fp + fn + smooth)).mean()
        if self.name == "dice":
            return dice
        if self.name == "bce_dice":
            weight = self.options.get("bce_weight", 0.5)
            bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
            return weight * bce + (1 - weight) * dice
        if self.name in ("tversky", "focal_tversky"):
            alpha, beta = self.options["alpha"], self.options["beta"]
            error = 1 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
            if self.name == "focal_tversky":
                # Avoid a singular derivative at perfect overlap for powers below one.
                power = self.options["tversky_power"]
                return torch.where(error > 0, error.clamp_min(1e-12).pow(power), error).mean()
            return error.mean()
        alpha = self.options.get("focal_alpha", 0.25)
        gamma = self.options.get("focal_gamma", 2.0)
        pt = p * targets + (1 - p) * (1 - targets)
        balance = alpha * targets + (1 - alpha) * (1 - targets)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        focal = (balance * (1 - pt).pow(gamma) * bce).mean()
        if self.name == "focal_dice":
            weight = self.options.get("focal_weight", 0.5)
            return weight * focal + (1 - weight) * dice
        return focal


def build_loss(name="bce_tversky", **kwargs):
    """Build a binary segmentation loss from the selected experiment settings."""
    if name == "bce_tversky":
        return BCETverskyLoss(**kwargs)
    if name == "bce":
        return nn.BCEWithLogitsLoss(**kwargs)
    if name in REPORT_LOSSES:
        if name in ("tversky", "focal_tversky"):
            if not {"alpha", "beta"} <= kwargs.keys():
                raise ValueError("Tversky requires explicit alpha and beta")
            if min(kwargs["alpha"], kwargs["beta"]) < 0 or kwargs["alpha"] + kwargs["beta"] == 0:
                raise ValueError("Tversky coefficients must be nonnegative and not both zero")
            if name == "focal_tversky" and kwargs.get("tversky_power", 0) <= 0:
                raise ValueError("Focal Tversky requires an explicit positive power")
        return ReportLoss(name, kwargs)
    raise ValueError(f"Unknown loss: {name}")
