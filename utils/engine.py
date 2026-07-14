import torch

from metrics import confusion_matrix, metrics_from_confusion


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, num_classes: int):
    model.eval()
    total_loss = 0.0
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        total_loss += criterion(logits, masks).item() * images.size(0)
        matrix += confusion_matrix(logits, masks, num_classes)
    metrics = metrics_from_confusion(matrix.cpu())
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics
