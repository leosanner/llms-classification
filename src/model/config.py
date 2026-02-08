from collections.abc import Sequence
from dataclasses import dataclass
from schemas import ModelConfig


@dataclass(kw_only=True)
class RuntimeConfig:
    models_configuration: dict[int, ModelConfig]
