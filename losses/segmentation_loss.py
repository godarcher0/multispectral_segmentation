"""定义交叉熵与 Soft Dice 加权组合的语义分割损失。"""

import torch
from torch import nn
from torch.nn import functional as F


class SegmentationLoss(nn.Module):
    """联合优化像素分类准确性与类别区域重合度。"""

    def __init__(self, num_classes: int, dice_weight: float = 0.5) -> None:
        """设置类别数以及 Dice Loss 在总损失中的权重。"""
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """根据模型 logits 和类别掩码计算标量组合损失。"""
        cross_entropy = F.cross_entropy(logits, target)
        probabilities = logits.softmax(dim=1)
        one_hot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = (probabilities * one_hot).sum(dims)
        denominator = probabilities.sum(dims) + one_hot.sum(dims)
        dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()
        return (1.0 - self.dice_weight) * cross_entropy + self.dice_weight * dice_loss
