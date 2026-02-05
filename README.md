# LangGraph Multiple LLMs Classification

This project classifies scientific articles into Environmental Impact Assessment (EIA) stages using a LangGraph-based voting workflow across multiple LLMs. It loads articles from `src/data/eia_articles.csv`, runs three model nodes in parallel, and merges their responses into a single summary classification.

**Graph Flow**

```mermaid
flowchart LR
    Start([START]) --> M1[model_1]
    Start --> M2[model_2]
    Start --> M3[model_3]

    M1 --> Merge[merge]
    M2 --> Merge
    M3 --> Merge

    Merge --> End([END])
```

If your Markdown viewer does not render Mermaid, see the static diagram below:

![Graph flow](image.png)

**How It Works**

- Each article is transformed into a structured prompt (`src/model/prompt.py`).
- Three LLM nodes run in parallel (`src/model/node.py`).
- The merge step performs a majority vote on the `relation` field and aggregates the most common EIA stages (`src/model/node.py`).
- EIA stage labels are defined in `src/model/consts.py`.
- The workflow is built with LangGraph in `src/model/graph.py`.

**Response Format**

Each model node returns a `ModelResponse` and the merge step emits a `SummaryModels` output.

Model response fields (`src/model/state.py`):

- `relation`: boolean indicating whether the article is related to any EIA stage.
- `related_areas`: list of EIA stages when `relation` is true, or `None` if not related.
- `justify`: short explanation for the decision.

Merged summary fields (`src/model/schemas.py`):

- `relation`: majority vote across models.
- `common_areas_founded`: list of the most common EIA stages across the models, or `None` when not related.
- `justification`: concatenated model explanations when no relation is found, or empty when a relation is found.

Example summary output (shape only):

```json
{
  "relation": true,
  "common_areas_founded": ["impact identification", "impact prediction"],
  "justification": ""
}
```

**Running The Pipeline**

1. Install dependencies (example):

```bash
pip install -e .
```

2. Execute the graph runner:

```bash
python src/model/main.py
```

The runner will load the first article from `src/data/eia_articles.csv`, invoke the graph, and print the response.

**Configuration Pointers**

- Models and providers: `src/model/consts.py`
- Prompt format: `src/model/prompt.py`
- Graph topology: `src/model/graph.py`
