from state import Article
from langchain.messages import HumanMessage

SYSTEM_PROMPT = ""


def build_user_structured_prompt(article: Article) -> HumanMessage:
    if article.keywords is not None:
        kw = " ".join(article.keywords)
    else:
        kw = "Keywords were not provided"

    return HumanMessage(
        f"Title: {article.title}\nAbstract:{article.abstract}\nKeywords:{kw}"
    )
