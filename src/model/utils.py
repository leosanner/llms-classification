import pandas as pd
from state import Article
import ast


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
