from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    feedback_dir: str = "data/feedback"
    seed: int = 42
    train_steps: tuple[int, int] = (1, 30)
    val_steps: tuple[int, int] = (31, 40)
    test_steps: tuple[int, int] = (41, 49)


@dataclass
class ModelConfig:
    embedding_dim: int = 128
    memory_dim: int = 128
    time_dim: int = 32
    message_dim: int = 8
    dropout: float = 0.3
    epochs: int = 20
    batch_size: int = 512
    learning_rate: float = 1e-3
    patience: int = 4
    fast_explanation_iterations: int = 50
    full_explanation_iterations: int = 300


@dataclass
class DriftConfig:
    mmd_threshold: float = 0.08
    gamma: float | None = None
    min_flagged_samples: int = 30
    reference_size: int = 1000


@dataclass
class Settings:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    risk_threshold: float = 0.5
    precision_target: float = 0.9
    shadow_mode: bool = False
    artifacts_dir: str = "artifacts"
    mlflow_uri: str = "mlruns"
    experiment_name: str = "flowsentry"

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> "Settings":
        path = Path(path)
        if not path.exists():
            return cls()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls(
            data=DataConfig(**raw.pop("data", {})),
            model=ModelConfig(**raw.pop("model", {})),
            drift=DriftConfig(**raw.pop("drift", {})),
            **raw,
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def ensure_directories(self) -> None:
        for value in (
            self.data.raw_dir,
            self.data.processed_dir,
            self.data.feedback_dir,
            self.artifacts_dir,
        ):
            Path(value).mkdir(parents=True, exist_ok=True)

