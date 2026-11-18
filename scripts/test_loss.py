import torch
from src.engine.losses import FocalLoss, CombinedLoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logits = torch.randn(2, 1, 352, 352, device=device, requires_grad=True)
targets = torch.randint(0, 2, (2, 1, 352, 352), device=device).float()

focal_loss = FocalLoss().to(device)
combined_loss = CombinedLoss().to(device)

loss1 = focal_loss(logits, targets)
loss2 = combined_loss(logits, targets)

loss2.backward()

print("Focal Loss:", loss1.item())
print("Combined Loss:", loss2.item())
print("Gradient exists:", logits.grad is not None)
print("Device:", device)