# LangGraph EIA Article Classification

Classifies scientific articles into Environmental Impact Assessment (EIA) stages using a LangGraph workflow with 3 LLM voters.

## Overview

- Input dataset: `src/data/eia_articles.csv`
- Graph: `START -> (model_1, model_2, model_3 in parallel) -> merge -> process_model_summary -> END`
- Each model returns a structured `ModelResponse`
- `merge` combines model votes into `SummaryModels`
- Results are saved as JSON files per article

If your Markdown viewer does not render Mermaid, use the static diagram in `image.png`.

```mermaid
flowchart LR
    Start([START]) --> M1[model_1]
    Start --> M2[model_2]
    Start --> M3[model_3]

    M1 --> Merge[merge]
    M2 --> Merge
    M3 --> Merge

    Merge --> Save[process_model_summary]
    Save --> End([END])
```

## Project Structure

- `src/model/main.py`: async runner that loads articles and invokes the graph
- `src/model/graph.py`: graph topology and node wiring
- `src/model/node.py`: model calls, voting logic, and merge behavior
- `src/model/prompt.py`: system and user prompt builders
- `src/model/consts.py`: available EIA stages and model/provider configuration
- `src/model/utils.py`: serialization and output persistence

## Setup

Python `>=3.12` is required.

Install dependencies:

```bash
pip install -e .
```

or with `uv`:

```bash
uv sync
```

## Run

```bash
python src/model/main.py
```

Current runner behavior (`src/model/main.py`):

- Reads all rows from `src/data/eia_articles.csv`
- Processes only the first 2 articles (`articles[:2]`)
- Limits concurrency with `Semaphore(3)`
- Saves aggregated execution output to `fallback.json`
- Saves per-article JSON into:
  - `src/model_output/related/`
  - `src/model_output/not_related/`
  - `src/model_output/fuzzy/`

## Output Schema

### ModelResponse (`src/model/schemas.py`)

- `relation`: `bool`
- `related_areas`: `Sequence[EIAStage] | None`
- `justify`: `str`

### SummaryModels (`src/model/schemas.py`)

- `relation`: `bool`
- `common_areas_founded`: `Sequence[str] | None`
- `justification`: `str`
- `fuzzy`: `bool` (default `False`)

Example:

```json
{
  "relation": true,
  "common_areas_founded": ["IMPACT_IDENTIFICATION", "IMPACT_PREDICTION"],
  "justification": "Model:qwen2.5:3b-instruct,...",
  "fuzzy": false
}
```

## Configuration

- Model selection and providers: `src/model/consts.py` (`MODELS_CONFIG`)
- Base model initialization: `src/model/llm.py`
- EIA stage descriptions: `src/data/eia_stages.json`
