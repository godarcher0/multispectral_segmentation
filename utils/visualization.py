"""将类别掩码和多光谱影像保存为便于查看的 PNG 图片。"""

from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_PALETTE = np.asarray(
    [[0, 0, 0], [235, 90, 70], [70, 180, 110]], dtype=np.uint8
)


def save_color_mask(mask: np.ndarray, path: str | Path) -> None:
    """按预设调色板将类别索引掩码保存为彩色 PNG。"""
    if mask.ndim != 2:
        raise ValueError(f"mask must be [H, W], got {mask.shape}")
    if mask.min() < 0 or mask.max() >= len(DEFAULT_PALETTE):
        raise ValueError("mask contains a class outside the visualization palette")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(DEFAULT_PALETTE[mask]).save(path)


def save_rgb_preview(image: np.ndarray, path: str | Path) -> None:
    """拉伸影像前三个波段并保存为仅供查看的 RGB 预览图。"""
    rgb = np.moveaxis(image[:3], 0, -1)
    low, high = np.percentile(rgb, (1, 99))
    rgb = np.clip((rgb - low) / max(high - low, 1e-6), 0, 1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)
