from pathlib import Path
from dataclasses import asdict
import os
import json
import pandas as pd
from state import Article, State
import ast

SRC = Path(__file__).parent.parent


def load_paths(dir_name: str) -> list[Path]:
    MODEL_OUTPUT = SRC / dir_name
    FUZZY_FOLDER = MODEL_OUTPUT / "fuzzy"
    RELATED_FOLDER = MODEL_OUTPUT / "related"
    NOT_RELATED_FOLDER = MODEL_OUTPUT / "not_related"

    return [MODEL_OUTPUT, FUZZY_FOLDER, RELATED_FOLDER, NOT_RELATED_FOLDER]


def isNaN(val) -> bool:
    return val != val


def get_series_content(series: pd.Series) -> dict:
    title = series.loc["Title"]
    abstract = series["Abstract"] if not (isNaN(series["Keywords"])) else None

    kw = (
        ast.literal_eval(series["Keywords"])
        if (len(series["Keywords"]) > 1) and (not (isNaN(series["Keywords"])))
        else None
    )

    if kw is not None:
        kw = [k.lower().strip() for k in kw]

    return {
        "title": title,
        "abstract": abstract,
        "keywords": kw,
    }


def format_series_to_article(series: pd.Series) -> Article:
    series_content = get_series_content(series)

    return Article(
        title=series_content["title"],
        abstract=series_content["abstract"],
        keywords=series_content["keywords"],
    )


def count_terms():
    pass


def save_content(content_to_save: dict, id_: int, folder_path: Path) -> None:
    os.makedirs(folder_path, exist_ok=True)

    with open(folder_path / f"{id_}.json", "w", encoding="utf8") as file:
        json.dump(content_to_save, file, ensure_ascii=False, indent=2)


def turn_state_into_dict(state: State):
    content_to_dump = {}
    content_to_dump["article"] = asdict(state["article"])
    content_to_dump["models"] = []
    content_to_dump["summary_models"] = asdict(state["summary_models"])

    for model in [state["model1"], state["model2"], state["model3"]]:
        content_to_dump["models"].append(
            {
                "metadata": asdict(model.model_metadata),
                "response": model.model_response.model_dump(),
            }
        )

    return content_to_dump


def save_article(state: State, id_: int, folder_name: str = "model_output") -> None:
    _, FUZZY_FOLDER, RELATED_FOLDER, NOT_RELATED_FOLDER = load_paths(folder_name)

    fuzzy = state["summary_models"].fuzzy
    relation = state["summary_models"].relation
    state_into_dict = turn_state_into_dict(state=state)

    match relation:
        case True:
            save_content(state_into_dict, id_, folder_path=RELATED_FOLDER)

        case False:
            if fuzzy:
                save_content(state_into_dict, id_, folder_path=FUZZY_FOLDER)
            else:
                save_content(state_into_dict, id_, folder_path=NOT_RELATED_FOLDER)
