from pydantic import Field, BaseModel
from consts import EIAStage
from typing import Sequence
from dataclasses import dataclass

eia_stages = [stage.name for stage in EIAStage]


@dataclass(kw_only=True)
class ModelConfig:
    model: str = "qwen2.5:3b"
    model_provider: str = "ollama"


@dataclass(kw_only=True)
class SummaryModels:
    common_areas_founded: Sequence[str] | None
    justification: str
    relation: bool
    fuzzy: bool = False


@dataclass(kw_only=True, frozen=True)
class ModelMetadata:
    model_configuration: ModelConfig


class ModelResponse(BaseModel):
    relation: bool = Field(
        ...,
        description="Classify if document has (true) relationship with any area or does not (false).",
    )
    related_areas: Sequence[EIAStage] | None = Field(
        ...,
        description="The Environment Impact Assessment areas that the article is related with, if there's not a strong relationship, just return None python type.",
    )
    justify: str = Field(
        ...,
        description="The justification of model choices, why 'x' area is related with the current article, if there is 0 areas related, the model should give a brief explanation about why nothing related to the subject.",
    )


@dataclass(kw_only=True)
class Article:
    title: str
    abstract: str = "Not informed."
    keywords: Sequence[str] | None


@dataclass(kw_only=True, frozen=True)
class ModelOutput:
    model_response: ModelResponse
    model_metadata: ModelMetadata


@dataclass(kw_only=True, frozen=True)
class EIAStageExplained:
    stage: str
    description: str
