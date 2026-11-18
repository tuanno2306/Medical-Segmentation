import torch
from src.metrics.segmentation_metrics import dice_score, iou_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

targets = torch.randint(0, 2, (2, 1, 352, 352), device=device).float()

logits = torch.randn(2, 1, 352, 352, device=device)

dice = dice_score(logits, targets)
iou = iou_score(logits, targets)

print("Dice:", dice.item())
print("IoU:", iou.item())
print("Device:", device)

perfect_logits = torch.where(
    targets > 0.5,
    torch.tensor(10.0, device=device),
    torch.tensor(-10.0, device=device)
)

print("Perfect Dice:", dice_score(perfect_logits, targets).item())
print("Perfect IoU:", iou_score(perfect_logits, targets).item())
