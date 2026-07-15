"""训练并验证 TinyUNet，保存最佳模型、最新断点和训练历史。

运行示例：
    python train.py
    python train.py --epochs 10 --batch-size 8 --device auto
    python train.py --data-dir data/demo --output-dir outputs/demo --lr 0.0005
    python train.py --epochs 20 --resume outputs/last.pt
    python train.py --help
"""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import MultispectralDataset
from losses import SegmentationLoss
from models import TinyUNet
from utils.config import Config
from utils.engine import evaluate_loader
from utils.transforms import RandomFlip


def seed_everything(seed: int) -> None:
    """固定 Python、NumPy 和 PyTorch 随机种子以提高可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    """根据请求和 CUDA 可用性选择训练设备。"""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def parse_args():
    """定义并解析数据、训练超参数、设备和断点参数。"""
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=defaults.data_dir)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--base-channels", type=int, default=defaults.base_channels)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def main() -> None:
    """构建数据、模型和优化器，执行训练验证并保存检查点。"""
    args = parse_args()
    config = Config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        base_channels=args.base_channels,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        saved_config = checkpoint["config"]
        # Architecture must match the checkpoint; runtime options may still be changed.
        config.in_channels = saved_config["in_channels"]
        config.num_classes = saved_config["num_classes"]
        config.base_channels = saved_config["base_channels"]
    seed_everything(config.seed)
    device = choose_device(args.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save(output_dir / "config.json")

    train_set = MultispectralDataset(config.data_dir, "train", transform=RandomFlip())
    val_set = MultispectralDataset(config.data_dir, "val")
    loader_args = dict(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)

    model = TinyUNet(config.in_channels, config.num_classes, config.base_channels).to(device)
    criterion = SegmentationLoss(config.num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    start_epoch, best_miou = 0, -1.0
    history_path = output_dir / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if args.resume and history_path.exists() else []

    if args.resume:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        best_miou = checkpoint.get("best_miou", -1.0)
        print(f"Resumed from epoch {start_epoch}")

    print(f"device={device}, train={len(train_set)}, val={len(val_set)}")
    for epoch in range(start_epoch, config.epochs):
        model.train()
        total_train_loss = 0.0
        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * images.size(0)

        train_loss = total_train_loss / len(train_set)
        validation = evaluate_loader(model, val_loader, criterion, device, config.num_classes)
        record = {"epoch": epoch + 1, "train_loss": train_loss, **validation}
        history.append(record)
        print(
            f"epoch {epoch + 1:03d}/{config.epochs} "
            f"train_loss={train_loss:.4f} val_loss={validation['loss']:.4f} "
            f"mIoU={validation['miou']:.4f}"
        )

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_miou": max(best_miou, validation["miou"]),
            "config": asdict(config),
        }
        torch.save(state, output_dir / "last.pt")
        if validation["miou"] > best_miou:
            best_miou = validation["miou"]
            torch.save(state, output_dir / "best.pt")
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
