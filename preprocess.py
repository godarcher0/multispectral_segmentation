"""生成可学习的四波段、三类别合成数据，用于打通分割流程。"""

import argparse
import json
from pathlib import Path

import numpy as np


def make_sample(size: int, rng: np.random.Generator):
    """生成一幅含圆形和矩形目标的四波段影像及其类别掩码。"""
    yy, xx = np.mgrid[:size, :size]
    mask = np.zeros((size, size), dtype=np.int64)

    radius = rng.integers(size // 8, size // 4)
    center_x = rng.integers(radius, size - radius)
    center_y = rng.integers(radius, size - radius)
    circle = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2
    mask[circle] = 1

    width = rng.integers(size // 5, size // 3)
    height = rng.integers(size // 5, size // 3)
    left = rng.integers(0, size - width)
    top = rng.integers(0, size - height)
    mask[top : top + height, left : left + width] = 2

    # Each class has a distinct four-band signature, plus spatial variation/noise.
    signatures = np.asarray(
        [[0.15, 0.20, 0.18, 0.12], [0.72, 0.28, 0.22, 0.32], [0.18, 0.42, 0.30, 0.82]],
        dtype=np.float32,
    )
    image = signatures[mask].transpose(2, 0, 1)
    illumination = 0.06 * (xx / max(size - 1, 1))[None, ...]
    image += illumination.astype(np.float32)
    image += rng.normal(0, 0.035, image.shape).astype(np.float32)
    return np.clip(image, 0, 1).astype(np.float32), mask


def generate_dataset(output: Path, size: int, counts: dict[str, int], seed: int) -> None:
    """按 train、val、test 数量生成 NPZ 样本并写入元数据。"""
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    for split, count in counts.items():
        split_dir = output / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for old_file in split_dir.glob("*.npz"):
            old_file.unlink()
        for index in range(count):
            image, mask = make_sample(size, rng)
            np.savez_compressed(split_dir / f"sample_{index:04d}.npz", image=image, mask=mask)
        print(f"{split}: wrote {count} samples to {split_dir}")

    metadata = {"image_shape": [4, size, size], "num_classes": 3, "counts": counts, "seed": seed}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def parse_args():
    """定义并解析合成数据的输出目录、尺寸、数量和随机种子。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--train-count", type=int, default=48)
    parser.add_argument("--val-count", type=int, default=12)
    parser.add_argument("--test-count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_dataset(
        args.output,
        args.size,
        {"train": args.train_count, "val": args.val_count, "test": args.test_count},
        args.seed,
    )
