"""指标包：统一导出混淆矩阵及分割指标计算函数。"""

from .segmentation_metrics import confusion_matrix, metrics_from_confusion

__all__ = ["confusion_matrix", "metrics_from_confusion"]
