import torch


@torch.no_grad()
def confusion_matrix(logits: torch.Tensor, target: torch.Tensor, num_classes: int):
    prediction = logits.argmax(dim=1)
    valid = (target >= 0) & (target < num_classes)
    indices = num_classes * target[valid] + prediction[valid]
    return torch.bincount(indices, minlength=num_classes**2).reshape(num_classes, num_classes)


def metrics_from_confusion(matrix: torch.Tensor) -> dict[str, float]:
    matrix = matrix.float()
    true_positive = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - true_positive
    iou = true_positive / union.clamp_min(1)
    accuracy = true_positive.sum() / matrix.sum().clamp_min(1)
    result = {"pixel_accuracy": accuracy.item(), "miou": iou.mean().item()}
    result.update({f"iou_class_{i}": value.item() for i, value in enumerate(iou)})
    return result
