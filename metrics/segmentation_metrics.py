"""根据像素级预测构建混淆矩阵，并计算准确率和 IoU。"""

import torch


@torch.no_grad()
def confusion_matrix(logits: torch.Tensor, target: torch.Tensor, num_classes: int):
    """将 logits 转为类别预测，统计真实类别到预测类别的像素数量。"""
    prediction = logits.argmax(dim=1)
    valid = (target >= 0) & (target < num_classes)
    indices = num_classes * target[valid] + prediction[valid]
    return torch.bincount(indices, minlength=num_classes**2).reshape(num_classes, num_classes)


def metrics_from_confusion(matrix: torch.Tensor) -> dict[str, float]:
    """从混淆矩阵计算 Pixel Accuracy、mIoU 和每类 IoU。"""
    matrix = matrix.float()
    true_positive = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - true_positive
    iou = true_positive / union.clamp_min(1)
    accuracy = true_positive.sum() / matrix.sum().clamp_min(1)
    result = {"pixel_accuracy": accuracy.item(), "miou": iou.mean().item()}
    result.update({f"iou_class_{i}": value.item() for i, value in enumerate(iou)})
    return result
