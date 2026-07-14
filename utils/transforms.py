import random

import torch


class RandomFlip:
    """Apply the same random flips to an image and its segmentation mask."""

    def __init__(self, probability: float = 0.5) -> None:
        self.probability = probability

    def __call__(self, image: torch.Tensor, mask: torch.Tensor):
        if random.random() < self.probability:
            image = torch.flip(image, dims=(-1,))
            mask = torch.flip(mask, dims=(-1,))
        if random.random() < self.probability:
            image = torch.flip(image, dims=(-2,))
            mask = torch.flip(mask, dims=(-2,))
        return image, mask
