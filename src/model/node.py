from langgraph.graph.state import RunnableConfig
from utils import save_article
from llm import base_llm
from state import State
from schemas import (
    ModelConfig,
    SummaryModels,
    ModelOutput,
    ModelMetadata,
    ModelResponse,
)
from typing import Literal, Sequence
from consts import MODELS_CONFIG
from langchain.messages import SystemMessage
from prompt import build_user_structured_prompt, SYSTEM_PROMPT
from collections import Counter
from rich import print

MODEL_NAME = Literal[
    "qwen3b",
    "qwen7b",
    "gpt20b",
    "gemini",
    "llama3",
    "mistral",
    "phi4",
    "claude",
    "chatGPT",
]


def eval_model_responses(model_responses: Sequence[ModelOutput]) -> SummaryModels:
    model_votes = Counter(
        [response.model_response.relation for response in model_responses]
    )
    if model_votes[False] >= model_votes[True]:
        return SummaryModels(
            common_areas_founded=None,
            justification="\n".join(
                [
                    f"Model:{response.model_metadata.model_configuration.model},\nResponse:{response.model_response.justify}"
                    for response in model_responses
                ]
            ),
            relation=False,
        )

    areas_with_relation = dict(
        Counter(
            [
                eia_stage.name
                for response in model_responses
                if response.model_response.related_areas is not None
                for eia_stage in response.model_response.related_areas
            ]
        )
    )
    areas_with_relation = [
        term for term, frequency in areas_with_relation.items() if frequency > 1
    ]
    if areas_with_relation is None:

        return SummaryModels(
            relation=False,
            common_areas_founded=[],
            justification="Each model founded a different related EIA stage",
            fuzzy=True,
        )

    return SummaryModels(
        common_areas_founded=areas_with_relation,
        justification="\n".join(
            [
                f"Model:{response.model_metadata.model_configuration.model},\nResponse:{response.model_response.justify}"
                for response in model_responses
            ]
        ),
        relation=True,
    )


def model_config(
    model_name: MODEL_NAME,
) -> ModelConfig:
    model_information = MODELS_CONFIG.get(model_name)

    if not model_information:
        raise ValueError

    return ModelConfig(
        model=model_information.get("model", ""),
        model_provider=model_information.get("model_provider", ""),
    )


async def call_model_base(state: State, model_name: MODEL_NAME) -> ModelOutput:
    model_configuration = model_config(model_name)
    model, model_provider = (
        model_configuration.model,
        model_configuration.model_provider,
    )

    model_metadata: ModelMetadata = ModelMetadata(
        model_configuration=model_configuration
    )

    llm = (
        base_llm()
        .with_structured_output(ModelResponse)
        .with_config(
            config={"configurable": {"model": model, "model_provider": model_provider}}
        )
    )
    response = await llm.ainvoke(
        [SystemMessage(SYSTEM_PROMPT), build_user_structured_prompt(state["article"])]
    )

    if not isinstance(response, ModelResponse):
        raise ValueError

    return ModelOutput(model_response=response, model_metadata=model_metadata)


async def model_1(state: State) -> dict[str, ModelOutput]:
    response = await call_model_base(state=state, model_name="chatGPT")

    return {"model1": response}


async def model_2(state: State) -> dict[str, ModelOutput]:
    response = await call_model_base(state=state, model_name="claude")

    return {"model2": response}


async def model_3(state: State) -> dict[str, ModelOutput]:
    response = await call_model_base(state=state, model_name="gemini")

    return {"model3": response}


def merge(state: State) -> dict[str, SummaryModels]:
    model_1_response = state["model1"]
    model_2_response = state["model2"]
    model_3_response = state["model3"]

    model_summary = eval_model_responses(
        model_responses=[model_1_response, model_2_response, model_3_response]
    )

    return {"summary_models": model_summary}


def process_model_summary(state: State, config: RunnableConfig) -> State:
    thread_id = config.get("configurable", {}).get("thread_id", "")
    folder_name = config.get("configurable", {}).get("folder_name", "")

    print(f"{thread_id=}")
    save_article(state, id_=thread_id, folder_name=folder_name)

    return state
