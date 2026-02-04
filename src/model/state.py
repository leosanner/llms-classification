from langchain.messages import SystemMessage
from dataclasses import dataclass
from collections.abc import Sequence
from consts import EIAStage
from typing import TypedDict
from pydantic import BaseModel, Field

eia_stages = [stage.name for stage in EIAStage]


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


class InputState(TypedDict):
    article: Article


class State(TypedDict):
    article: Article
    model1: ModelResponse
    model2: ModelResponse
    model3: ModelResponse
    system_prompt: SystemMessage
