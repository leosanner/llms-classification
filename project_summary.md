# Project Technical Summary: Graph-Based EIA Classification

## 1) Purpose

This project classifies scientific articles against Environmental Impact Assessment (EIA) stages using a LangGraph workflow with three independent LLM evaluators and one merge step.

Core objective:

- Decide whether an article is related to one or more EIA stages.
- If related, identify common stages supported by multiple model votes.

---

## 2) End-to-End Execution Flow

Main runner: `src/model/main.py`

Execution pipeline:

1. `load_eia_articles()` reads `src/data/eia_articles.csv` and maps each row into an `Article` dataclass.
2. `build_graph()` constructs and compiles the LangGraph DAG.
3. `process_article()` invokes the graph asynchronously with `RunnableConfig(configurable={"thread_id": idx, "folder_name": folder_name})`.
4. `asyncio.gather(..., return_exceptions=True)` processes multiple articles concurrently (bounded by `Semaphore(3)`).
5. `save_articles_output()` writes non-exception graph outputs into `fallback.json`.

---

## 3) Graph Topology and Concurrency Model

Graph builder: `src/model/graph.py`

Declared DAG:

- `START -> model_1`
- `START -> model_2`
- `START -> model_3`
- `model_1 -> merge`
- `model_2 -> merge`
- `model_3 -> merge`
- `merge -> process_model_summary`
- `process_model_summary -> END`

Technical implications:

- `model_1`, `model_2`, and `model_3` are fan-out parallel branches for the same article input.
- `merge` is a synchronization barrier: it runs only after all three model nodes complete.
- `process_model_summary` is a post-merge side-effect node (persisting outputs).
- Graph is compiled with in-memory checkpointing via `InMemorySaver()`.

---

## 4) State Contracts and Typed Data Model

State definitions: `src/model/state.py`

Input schema:

- `InputState.article: Article`

Internal/output state (`State`):

- `article: Article`
- `model1: ModelOutput`
- `model2: ModelOutput`
- `model3: ModelOutput`
- `system_prompt: SystemMessage` (declared, not explicitly populated by nodes)
- `summary_models: SummaryModels`

Primary schemas: `src/model/schemas.py`

- `Article`: title, abstract, keywords
- `ModelResponse` (Pydantic): `relation`, `related_areas`, `justify`
- `ModelOutput`: model metadata + validated `ModelResponse`
- `SummaryModels`: merged decision (`relation`, `common_areas_founded`, `justification`, `fuzzy`)

---

## 5) Node Responsibilities

Implementation: `src/model/node.py`

### `model_1`, `model_2`, `model_3`

- Each node calls `call_model_base(...)` with a different configured model key:
  - `model_1 -> mistral`
  - `model_2 -> llama3`
  - `model_3 -> phi4`
- Returns partial state updates:
  - `{"model1": ModelOutput}`
  - `{"model2": ModelOutput}`
  - `{"model3": ModelOutput}`

### `call_model_base`

- Builds model/provider from `MODELS_CONFIG` (`src/model/consts.py`).
- Gets a configurable base chat model from `base_llm()` (`src/model/llm.py`).
- Enforces structured output using `with_structured_output(ModelResponse)`.
- Sends:
  - system message: `SYSTEM_PROMPT`
  - user message: `build_user_structured_prompt(article)`
- Returns a strongly typed `ModelOutput`.

### `merge`

- Collects `model1`, `model2`, `model3`.
- Runs `eval_model_responses(...)` to produce `summary_models`.

### `process_model_summary`

- Reads `thread_id` and `folder_name` from `RunnableConfig`.
- Persists article result through `save_article(...)`.
- Returns state unchanged.

---

## 6) Voting and Merge Logic

Merge algorithm: `eval_model_responses(...)` in `src/model/node.py`

Step-by-step:

1. Count boolean votes of each model’s `relation`.
2. If `False >= True`, global decision is `relation=False` and no common areas are returned.
3. If positive votes win:
   - Gather all `related_areas` stage names from positive responses.
   - Count stage frequencies.
   - Keep only stages with frequency `> 1` (majority agreement at stage level).
   - Return `relation=True` and `common_areas_founded=[agreed stages]`.

Interpretation:

- Project uses two levels of consensus:
  - Level 1: binary relation majority.
  - Level 2: stage overlap filter (`frequency > 1`), i.e., at least two models must mention the same stage.

---

## 7) Prompting and Domain Constraints

Prompt builder: `src/model/prompt.py`

Design:

- `SYSTEM_PROMPT` injects all allowed EIA stages from `src/data/eia_stages.json`.
- Instructions force conservative classification:
  - Only use listed stages.
  - Return `relation=false` when no strong match exists.
  - Keep output strictly inside `ModelResponse` schema.

User payload format:

- `"Title: ...\nAbstract: ...\nKeywords: ..."`

This keeps model outputs parseable and consistent for merge logic.

---

## 8) Persistence and Output Layout

Serialization logic: `src/model/utils.py`

`save_article(...)` routes each article result to one folder based on summary flags:

- `related/` when `summary_models.relation == True`
- `not_related/` when `relation == False` and `fuzzy == False`
- `fuzzy/` when `relation == False` and `fuzzy == True`

Output root is dynamic from `folder_name` config, e.g.:

- `src/model_output_1/related/5.json`

JSON structure per article:

- `article`: normalized article payload
- `models`: 3 model outputs (`metadata`, `response`)
- `summary_models`: merged decision and combined justifications

---

## 9) Example of Real Runtime Behavior

Observed in `src/model_output_1/related/5.json`:

- One model voted `relation=false`, two voted `relation=true`.
- Global summary remained `relation=true` (majority).
- `common_areas_founded` kept only stage(s) repeated by at least two positive votes, e.g. `["IMPACT_PREDICTION"]`.

This confirms the intended ensemble behavior: tolerate one dissenting model while keeping only overlapping stage labels.

---

## 10) Implementation Notes (Current Code Behavior)

1. In `eval_model_responses(...)`, the branch `if areas_with_relation is None:` is effectively unreachable because `areas_with_relation` is always converted to a list before that check.
2. In `src/model/llm.py`, default model string is `"qwen2.5:7b-insctruct"`; this default is overridden in runtime by per-node `.with_config(...)`, but the default literal contains a typo (`insctruct`).
3. `State` declares `system_prompt`, but graph nodes do not write this key directly; prompt handling occurs inside `call_model_base(...)`.

These do not prevent current runs, but they are relevant for maintainability and future extensions.
