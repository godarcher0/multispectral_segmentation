"""加载模型，对单个 NPZ 样本预测，并按样本名保存掩码与预览图。

运行示例：
    python predict.py --input data/synthetic/test/sample_0000.npz
    python predict.py --checkpoint outputs/best.pt --input data/synthetic/test/sample_0001.npz
    python predict.py --input data/demo/test/sample_0000.npz --output-dir outputs/demo_predictions
    python predict.py --checkpoint outputs/last.pt --input data/synthetic/test/sample_0000.npz --device cuda:0
    python predict.py --help
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from models import TinyUNet
from utils.visualization import save_color_mask, save_rgb_preview


def main() -> None:
    """解析推理参数，恢复模型并输出 NPY 和 PNG 预测结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--input", required=True, help="Path to a sample .npz file")
    parser.add_argument(
        "--output-dir",
        default="outputs/prediction",
        help="Root directory; a subdirectory named after the input sample is created",
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint["config"]
    model = TinyUNet(config["in_channels"], config["num_classes"], config["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    input_path = Path(args.input)
    with np.load(input_path) as sample:
        image = sample["image"].astype(np.float32)
    if image.ndim != 3 or image.shape[0] != config["in_channels"]:
        raise ValueError(f"Expected [{config['in_channels']}, H, W], got {image.shape}")

    tensor = torch.from_numpy(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        mask = model(tensor).argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    output_dir = Path(args.output_dir) / input_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "mask.npy", mask)
    save_color_mask(mask, output_dir / "mask.png")
    save_rgb_preview(image, output_dir / "input_rgb.png")
    print(f"Saved prediction to {output_dir}")


if __name__ == "__main__":
    main()
