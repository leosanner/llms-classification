from enum import Enum
from pathlib import Path
import json
from dataclasses import dataclass

DATA_PATH = Path(__file__).parent.parent / "data/eia_stages.json"


@dataclass(kw_only=True, frozen=True)
class EIAStageExplained:
    stage: str
    description: str


def load_eia_stages() -> list[EIAStageExplained]:
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    return [
        EIAStageExplained(stage=stage_name, description=stage_description)
        for stage_name, stage_description in data.items()
    ]


class EIAStage(str, Enum):
    SCREENING = "screening"
    SCOPING = "scoping"
    ENVIRONMENTAL_BASELINE = "environmental baseline (baseline studies)"
    IMPACT_IDENTIFICATION = "impact identification"
    IMPACT_PREDICTION = "impact prediction"
    IMPACT_SIGNIFICANCE_EVALUATION = "impact significance evaluation"
    RISK_ANALYSIS = "risk analysis"
    ENVIRONMENTAL_MANAGEMENT_PLAN = "environmental management plan"
    TECHNICAL_REVIEW = "technical review"
    PUBLIC_PARTICIPATION = "public participation"
    DECISION_MAKING = "decision-making"
    FOLLOW_UP = "follow-up"


MODELS_CONFIG = {
    "qwen3b": {
        "model": "qwen2.5:3b-instruct",
        "model_provider": "ollama",
    },
    "qwen7b": {
        "model": "qwen2.5:7b-instruct",
        "model_provider": "ollama",
    },
    "gpt20b": {
        "model": "gpt-20b",
        "model_provider": "openai",
    },
    "gemini": {
        "model": "gemini-2.5-flash",
        "model_provider": "google_genai",
    },
    "llama3": {"model": "llama3.2:3b", "model_provider": "ollama"},
    "mistral": {"model": "mistral:latest", "model_provider": "ollama"},
    "phi4": {"model": "krith/phi-3.5-mini-instruct:IQ3_M", "model_provider": "ollama"},
    "chatGPT": {"model": "gpt-5-nano", "model_provider": "openai"},
    "claude": {"model": "claude-haiku-4-5", "model_provider": "anthropic"},
}
