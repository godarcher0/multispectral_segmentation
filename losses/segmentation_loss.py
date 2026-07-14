import torch
from torch import nn
from torch.nn import functional as F


class SegmentationLoss(nn.Module):
    """Cross entropy plus soft Dice loss."""

    def __init__(self, num_classes: int, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cross_entropy = F.cross_entropy(logits, target)
        probabilities = logits.softmax(dim=1)
        one_hot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = (probabilities * one_hot).sum(dims)
        denominator = probabilities.sum(dims) + one_hot.sum(dims)
        dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()
        return (1.0 - self.dice_weight) * cross_entropy + self.dice_weight * dice_loss
