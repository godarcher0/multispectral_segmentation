"""集中定义项目默认配置，并支持 JSON 格式的保存与加载。"""

from dataclasses import asdict, dataclass
from pathlib import Path
import json


@dataclass
class Config:
    """保存数据路径、模型结构和训练超参数。"""

    data_dir: str = "data/synthetic"
    output_dir: str = "outputs"
    in_channels: int = 4
    num_classes: int = 3
    base_channels: int = 16
    image_size: int = 128
    batch_size: int = 8
    epochs: int = 10
    learning_rate: float = 1e-3
    num_workers: int = 0
    seed: int = 42

    def save(self, path: str | Path) -> None:
        """将当前配置序列化为 JSON 文件。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        """从 JSON 文件读取并创建配置对象。"""
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**values)
