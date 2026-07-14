"""读取 NPZ 多光谱影像与分割掩码，并转换为 PyTorch Tensor。"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class MultispectralDataset(Dataset):
    """按数据划分读取 image [C,H,W] 和 mask [H,W]。"""

    def __init__(self, root: str | Path, split: str, transform=None) -> None:
        """收集指定划分下的 NPZ 文件，并保存可选的成对数据增强。"""
        self.sample_dir = Path(root) / split
        self.files = sorted(self.sample_dir.glob("*.npz"))
        self.transform = transform
        if not self.files:
            raise FileNotFoundError(
                f"No .npz samples found in {self.sample_dir}. Run preprocess.py first."
            )

    def __len__(self) -> int:
        """返回当前数据划分包含的样本数。"""
        return len(self.files)

    def __getitem__(self, index: int):
        """读取一个样本，校验形状并返回图像与掩码 Tensor。"""
        path = self.files[index]
        with np.load(path) as sample:
            image = sample["image"].astype(np.float32, copy=False)
            mask = sample["mask"].astype(np.int64, copy=False)

        if image.ndim != 3 or mask.shape != image.shape[1:]:
            raise ValueError(f"Invalid shapes in {path}: image={image.shape}, mask={mask.shape}")

        image_tensor = torch.from_numpy(image.copy())
        mask_tensor = torch.from_numpy(mask.copy())
        if self.transform is not None:
            image_tensor, mask_tensor = self.transform(image_tensor, mask_tensor)
        return image_tensor, mask_tensor
