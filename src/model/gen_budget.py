from langchain.messages import AIMessage, SystemMessage
from prompt import build_user_structured_prompt, SYSTEM_PROMPT
from schemas import Article, ModelMetadata, ModelConfig
from typing import Literal, get_args
import json
from llm import base_llm
from consts import MODELS_CONFIG
from main import load_eia_articles
from random import choices
from rich import print
from dotenv import load_dotenv

"""
Test each LLM model with 3 random Articles Content to simulate average token per call.
"""
""
MODEL_NAME = Literal["claude", "chatGPT", "gemini"]

load_dotenv()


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


def call_model(article: Article, model_name: MODEL_NAME):
    model_configuration = model_config(model_name)
    model, model_provider = (
        model_configuration.model,
        model_configuration.model_provider,
    )

    model_metadata: ModelMetadata = ModelMetadata(
        model_configuration=model_configuration
    )

    llm = base_llm().with_config(
        config={"configurable": {"model": model, "model_provider": model_provider}}
    )
    response = llm.invoke(
        [SystemMessage(SYSTEM_PROMPT), build_user_structured_prompt(article)]
    )

    return response, model_metadata


def main() -> None:
    summary_tokens = {}

    articles = load_eia_articles()
    random_choices = choices(articles, k=3)

    for model in get_args(MODEL_NAME):
        if model not in summary_tokens:
            summary_tokens[model] = []

        for choice in random_choices:
            response, metadata = call_model(choice, model)

            input_tokens = response.usage_metadata["input_tokens"]  # type: ignore
            output_tokens = response.usage_metadata["output_tokens"]  # type: ignore

            print(f"{input_tokens=}")
            print(f"{output_tokens=}")

            summary_tokens[model].append(
                {"input_tokens": input_tokens, "output_tokens": output_tokens}
            )

    print(summary_tokens)

    means = {}
    for model, token_summ in summary_tokens.items():
        print(f"{token_summ=}")
        token_input_mean = sum(
            [model_response["input_tokens"] for model_response in token_summ]
        ) / len(token_summ)

        token_output_mean = sum(
            [model_response["output_tokens"] for model_response in token_summ]
        ) / len(token_summ)

        means[model] = {
            "input_mean": token_input_mean,
            "output_mean": token_output_mean,
        }

    summary_tokens["means"] = means

    with open("models_budget.json", "w", encoding="utf8") as file:
        json.dump(summary_tokens, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
