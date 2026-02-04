from langchain.chat_models import init_chat_model, BaseChatModel
from typing import cast


def base_llm() -> BaseChatModel:
    model = cast(
        "BaseChatModel",
        init_chat_model(
            model="qwen2.5:7b-insctruct",
            temperature=0,
            model_provider="ollama",
            configurable_fields=("model", "model_provider", "temperature"),
        ),
    )

    assert hasattr(model, "with_config")
    assert hasattr(model, "ainvoke")

    return model
