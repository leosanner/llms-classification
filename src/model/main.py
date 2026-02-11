from pathlib import Path
import pandas as pd
from graph import build_graph
from utils import format_series_to_article, turn_state_into_dict
from schemas import Article
from langgraph.graph.state import RunnableConfig, CompiledStateGraph
import json
import asyncio
from asyncio import Semaphore
from state import State
from typing import cast

SRC = Path(__file__).parent.parent
DATA = SRC / "data"


def save_articles_output(d: list[dict | BaseException]) -> None:
    def verify_exceptions(v) -> bool:
        exceptions = (asyncio.CancelledError, asyncio.TimeoutError, Exception)
        if isinstance(v, exceptions):
            return True
        return False

    validated_content = [
        turn_state_into_dict(cast(State, value))
        for value in d
        if not verify_exceptions(value)
    ]

    with open("fallback.json", "w", encoding="utf-8") as file:
        json.dump(validated_content, file, ensure_ascii=False, indent=2)


def load_eia_articles() -> list[Article]:
    eia_articles = pd.read_csv(DATA / "eia_articles.csv", index_col=0)
    eia_articles.columns = ["Abstract", "Title", "Keywords", "fwci", "prediction (eia)"]

    articles_structured_format: list[Article] = []

    for _, article in eia_articles.iterrows():
        article_model_format = format_series_to_article(pd.Series(article))
        articles_structured_format.append(article_model_format)

    return articles_structured_format


async def process_article(
    article: Article,
    idx: int,
    sem: Semaphore,
    graph: CompiledStateGraph,
    folder_name: str = "model_output_2",
):
    async with sem:
        config = RunnableConfig(
            configurable={"thread_id": idx, "folder_name": folder_name}
        )
        return await graph.ainvoke(input={"article": article}, config=config)


async def main() -> None:
    graph = build_graph()
    articles = load_eia_articles()
    sem = Semaphore(3)

    articles_tasks = [
        asyncio.create_task(
            process_article(article, idx, sem, graph=graph), name=f"graph-idx-{idx}"
        )
        for idx, article in enumerate(articles)
    ]

    results = await asyncio.gather(*articles_tasks, return_exceptions=True)

    save_articles_output(results)


if __name__ == "__main__":
    asyncio.run(main())
