from dataclasses import asdict, dataclass
from pathlib import Path
import json


@dataclass
class Config:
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
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**values)
