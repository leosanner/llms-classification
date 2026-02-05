from pathlib import Path
import pandas as pd
from graph import build_graph
from utils import format_series_to_article
from rich import print
from schemas import Article
from typing import Sequence
from langgraph.graph.state import RunnableConfig
from callbacks import Monitor
import asyncio

SRC = Path(__file__).parent.parent
DATA = SRC / "data"


def load_eia_articles() -> Sequence[Article]:
    eia_articles = pd.read_csv(DATA / "eia_articles.csv", index_col=0)
    eia_articles.columns = ["Abstract", "Title", "Keywords", "fwci", "prediction (eia)"]

    articles_structured_format: Sequence[Article] = []

    for _, article in eia_articles.iterrows():
        article_model_format = format_series_to_article(pd.Series(article))
        articles_structured_format.append(article_model_format)

    return articles_structured_format


async def main() -> None:
    monitor = Monitor()
    graph = build_graph()

    config = RunnableConfig(configurable={"thread_id": 1})
    articles = load_eia_articles()

    for article in articles:
        response = await graph.ainvoke(input={"article": article}, config=config)

        print(response["justification"])
        break


if __name__ == "__main__":
    asyncio.run(main())
