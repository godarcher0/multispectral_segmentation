"""加载训练检查点，在指定数据划分上计算 loss、准确率和 IoU。

运行示例：
    python evaluate.py
    python evaluate.py --checkpoint outputs/best.pt --split test
    python evaluate.py --checkpoint outputs/last.pt --split val --batch-size 4
    python evaluate.py --data-dir data/demo --device cuda:0
    python evaluate.py --help
"""

import argparse
import json

import torch
from torch.utils.data import DataLoader

from datasets import MultispectralDataset
from losses import SegmentationLoss
from models import TinyUNet
from utils.engine import evaluate_loader


def main() -> None:
    """解析评估参数，恢复模型并输出 JSON 格式的评估结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint["config"]
    data_dir = args.data_dir or config["data_dir"]
    dataset = MultispectralDataset(data_dir, args.split)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = TinyUNet(config["in_channels"], config["num_classes"], config["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model"])
    result = evaluate_loader(model, loader, SegmentationLoss(config["num_classes"]), device, config["num_classes"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
