from typing import Sequence
from dataclasses import dataclass


@dataclass(kw_only=True)
class ModelConfig:
    model: str = "qwen2.5:3b"
    model_provider: str = "ollama"


@dataclass(kw_only=True)
class SummaryModels:
    common_areas_founded: Sequence[str] | None
    justification: str
    relation: bool
