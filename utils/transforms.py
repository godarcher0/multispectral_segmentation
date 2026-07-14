"""定义对多光谱影像和掩码同步执行的数据增强。"""

import random

import torch


class RandomFlip:
    """以指定概率同步随机翻转影像和分割掩码。"""

    def __init__(self, probability: float = 0.5) -> None:
        """设置水平翻转和垂直翻转各自的触发概率。"""
        self.probability = probability

    def __call__(self, image: torch.Tensor, mask: torch.Tensor):
        """同步执行随机水平、垂直翻转并返回增强后的数据。"""
        if random.random() < self.probability:
            image = torch.flip(image, dims=(-1,))
            mask = torch.flip(mask, dims=(-1,))
        if random.random() < self.probability:
            image = torch.flip(image, dims=(-2,))
            mask = torch.flip(mask, dims=(-2,))
        return image, mask
