from schemas import ModelOutput, SummaryModels
from langchain.messages import SystemMessage
from typing import TypedDict
from schemas import Article


class InputState(TypedDict):
    article: Article


class State(TypedDict):
    article: Article
    model1: ModelOutput
    model2: ModelOutput
    model3: ModelOutput
    system_prompt: SystemMessage
    summary_models: SummaryModels
