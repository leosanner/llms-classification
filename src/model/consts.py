from enum import Enum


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
        "model": "gemini",
        "model_provider": "google",
    },
}
