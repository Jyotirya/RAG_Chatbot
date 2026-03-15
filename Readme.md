# AI Research RAG Pipeline (LlamaIndex)

This project builds a complete Retrieval-Augmented Generation (RAG) workflow for AI papers.

It supports:

- PDF parsing to structured JSON
- JSON-first indexing (with PDF fallback)
- parent-child chunking
- hybrid retrieval (dense + BM25)
- query translation (multi-query)
- query-translation cache + heuristic fallback on rate-limit
- neighbor expansion (±2 chunks around hits)
- fresh per-query evidence-note extraction by default (optional precomputed-note mode)
- Chain-of-Note answer generation
- self-verification and answer revision
- evaluation and experiment benchmarking

---

## 1) Project purpose

The goal is to answer research questions grounded in your local paper collection.

Data source: [ai_rag_papers](ai_rag_papers)

Main user entrypoint: [run_llama_pipeline.py](run_llama_pipeline.py)

Evaluation entrypoint: [run_evaluation.py](run_evaluation.py)

---

## 2) End-to-end architecture

Pipeline stages:

1. Parse PDFs into structured JSON ([parse_all_pdfs.py](parse_all_pdfs.py), [pdf_parser.py](pdf_parser.py))
2. Load documents (prefer parsed JSON, fallback to raw PDFs) ([document_loader.py](document_loader.py))
3. Build vector index with parent-child chunk metadata ([llama_vector_store.py](llama_vector_store.py))
4. Retrieve using hybrid retrieval (vector + BM25 + RRF) ([llama_retrieval.py](llama_retrieval.py))
5. Expand retrieved context with neighbor chunks (±window, default 2) ([llama_retrieval.py](llama_retrieval.py))
6. Translate query into multiple variants (mandatory) ([query_translator.py](query_translator.py))
7. Generate grounded answer with Chain-of-Note ([chain_of_note.py](chain_of_note.py))
8. Verify claims and revise answer if unsupported ([chain_of_note.py](chain_of_note.py))

---

## 3) Folder and file overview

### Top-level execution files

- [run_llama_pipeline.py](run_llama_pipeline.py)
	- Run full QA pipeline for one query
	- Prints answer, sources, confidence, revision flag, top retrieved chunks

- [run_evaluation.py](run_evaluation.py)
	- Runs benchmark experiments over [queries.json](queries.json)
	- Writes reports to `evaluation_results/`
	- Supports retrieval-only mode and optional precomputed-note mode

- [build_chunk_index.py](build_chunk_index.py)
	- Pre-builds chunk index + embeddings once for faster subsequent runs

- [parse_all_pdfs.py](parse_all_pdfs.py)
	- Converts all PDFs to JSON into `parsed_papers/`

### Core RAG modules

- [pdf_parser.py](pdf_parser.py)
	- PDF to structured dict/JSON (`title`, `abstract`, `sections`, `full_text`, `metadata`)

- [document_loader.py](document_loader.py)
	- Loads documents for indexing
	- Priority: `parsed_papers/*.json` first, else `ai_rag_papers/*.pdf`

- [llama_vector_store.py](llama_vector_store.py)
	- Chroma-backed LlamaIndex storage
	- Parent-child chunking and flat chunking (~400-token default)
	- Stores hierarchy metadata for neighbor expansion
	- Stores precomputed extractive notes per chunk (`precomputed_note`)

- [llama_retrieval.py](llama_retrieval.py)
	- Dense retriever + BM25 retriever
	- RRF fusion
	- Neighbor expansion around each hit
	- Translated retrieval wrapper
	- Defensive filtering for malformed scores and BM25 fallback behavior

- [query_translator.py](query_translator.py)
	- Uses OpenRouter (OpenAI-compatible API) to produce alternate retrieval queries
	- Adds local cache and heuristic fallback when API rate limit is hit

- [chain_of_note.py](chain_of_note.py)
	- 4 stages: evidence extraction, reasoning, answer generation, verification
	- Produces structured output and optionally revised final answer
	- Includes safety fallback when precomputed notes are weak/noisy

- [prompts.py](prompts.py)
	- All prompt templates for Chain-of-Note stages

- [llm_adapters.py](llm_adapters.py)
	- Provider adapters (OpenAI-compatible / Anthropic / Ollama / mock)
	- Used by Chain-of-Note pipeline

### Evaluation package

- [evaluation/dataset.py](evaluation/dataset.py): dataset models and loader
- [evaluation/retrieval_eval.py](evaluation/retrieval_eval.py): retrieval metrics per query
- [evaluation/generation_eval.py](evaluation/generation_eval.py): generation quality metrics
- [evaluation/metrics.py](evaluation/metrics.py): shared metric primitives
- [evaluation/experiment_runner.py](evaluation/experiment_runner.py): experiment orchestration
- [evaluation/reporting.py](evaluation/reporting.py): summary/report writers
- [evaluation/llama_pipeline_adapter.py](evaluation/llama_pipeline_adapter.py): adapter that binds pipeline to evaluator schema

### Data and config files

- [queries.json](queries.json): benchmark queries/expectations
- [.env.example](.env.example): env template
- [requirements.txt](requirements.txt): dependencies
- [.gitignore](.gitignore): ignored paths

---

## 4) Setup instructions

### Prerequisites

- Linux/macOS/WSL recommended
- Python 3.10+
- Internet access for model APIs and embedding model download

### Step-by-step setup

1. Create environment

```bash
python3 -m venv venv
```

2. Activate

```bash
source venv/bin/activate
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Configure environment

```bash
cp .env.example .env
```

Then set values in `.env`.

Required for query translation / Chain-of-Note with OpenRouter:

- `OPENROUTER_API_KEY`

Optional:

- `OPENROUTER_BASE_URL` (default is already set in code)
- `OPENROUTER_MODEL`
- `QUERY_TRANSLATOR_MODEL`
- `CHAIN_OF_NOTE_MODEL`

---

## 5) How to run the project

### A) Parse PDFs to JSON (recommended first step)

```bash
python parse_all_pdfs.py
```

Output directory: `parsed_papers/`

### B) Build chunks + embeddings (+ precomputed notes)

After parsing JSON, build the vector index once. This step creates chunks,
embeddings, and stores `precomputed_note` metadata per chunk.

```bash
python build_chunk_index.py --chunking-strategy parent_child --embedding-model mini_lm
```

For flat chunking:

```bash
python build_chunk_index.py --chunking-strategy flat --flat-chunk-size 400 --embedding-model bge_base
```

### C) Ask a question and get final answer

```bash
python run_llama_pipeline.py --query "What are key limitations of retrieval augmented generation?"
```

You can choose strategy/model while running:

```bash
python run_llama_pipeline.py \
	--query "What are key limitations of retrieval augmented generation?" \
	--chunking-strategy parent_child \
	--embedding-model mini_lm \
	--reuse-index
```

Flat chunking (normal chunks, ~400 tokens):

```bash
python run_llama_pipeline.py \
	--query "What are key limitations of retrieval augmented generation?" \
	--chunking-strategy flat \
	--flat-chunk-size 400 \
	--embedding-model bge_base \
	--reuse-index
```

Output includes:

- final answer
- source document ids
- confidence
- whether verification revised answer
- top retrieved chunks

### D) Run benchmark experiments

```bash
python run_evaluation.py
```

By default, this runs answer generation with fresh notes per query.

With explicit strategy/model:

```bash
python run_evaluation.py --chunking-strategy flat --flat-chunk-size 400 --embedding-model bge_base
```

Speed/rate-limit friendly evaluation mode:

```bash
python run_evaluation.py \
	--reuse-index \
	--disable-answer-generation
```

Or keep answer generation but skip verification:

```bash
python run_evaluation.py --reuse-index --skip-self-verification
```

Optional: force precomputed notes during evaluation answer generation

```bash
python run_evaluation.py --use-precomputed-notes
```

Outputs in `evaluation_results/`:

- `summary.json`
- `metrics_table.md`
- `comparison_summary.md`
- one `result.json` per experiment

Generated answers and notes are stored in each experiment file under:

- `per_query[].pipeline_output.answer`
- `per_query[].pipeline_output.evidence_notes`

### E) Use the web interface (all-in-one)

You can run all major workflow actions from a webpage (parse, build chunks+notes,
ask query, run evaluation):

```bash
streamlit run web_app.py
```

The UI includes options for:

- chunking strategy (`parent_child` / `flat`)
- embedding model (`mini_lm` / `bge_base`)
- reuse existing index
- query-time generation/verification toggles
- evaluation metrics display

---

## 6) Why JSON-first loading is used

`parse_all_pdfs.py` gives clean, structured fields (`title`, `abstract`, sections) and removes some PDF noise.

The loader in [document_loader.py](document_loader.py) therefore uses:

1. structured JSON files (preferred)
2. raw PDF fallback if JSON is missing

This keeps workflow robust while still benefiting from preprocessing.

---

## 7) Query answering strategy currently implemented

Yes, the final pipeline now includes your requested strategy:

- query translation (mandatory multi-query)
- hybrid retrieval
- parent-child chunking
- ±2 neighbor retrieval expansion
- Chain-of-Note reasoning
- self-verification
- final revised grounded answer

Note: when using `--reuse-index`, runtime hierarchy is not reconstructed,
so neighbor expansion is effectively disabled for that run.

---

## 8) Configuration knobs (practical tuning)

Most runtime knobs are controlled in [run_llama_pipeline.py](run_llama_pipeline.py) and [evaluation/llama_pipeline_adapter.py](evaluation/llama_pipeline_adapter.py):

- `chunking_strategy` (`parent_child` or `flat`)
- `flat_chunk_size`
- `embedding_model` (`mini_lm` or `bge_base`)
- `similarity_top_k`
- `fusion_top_k`
- `neighbor_window`
- `translated_queries`
- `per_query_top_k`
- `enable_answer_generation`
- `skip_self_verification`
- `answer_model`
- `reuse_index` (CLI flag in runners)
- `disable_answer_generation` (evaluation CLI)
- `use_precomputed_notes` (evaluation CLI; default is False = fresh notes)

### Extra utility

Build index once (recommended for faster iterations):

```bash
python build_chunk_index.py --chunking-strategy parent_child --embedding-model mini_lm
```

---

## 9) Troubleshooting

### No final answer generated

- Check `.env` API key and endpoint values
- Ensure internet access to OpenRouter endpoint
- Try `enable_answer_generation=False` to isolate retrieval behavior

### Rate limit errors (429)

- Use `--reuse-index` to avoid repeated rebuild work
- Use evaluation retrieval-only mode: `--disable-answer-generation`
- Or reduce LLM calls with `--skip-self-verification`
- Query translation now uses local cache + heuristic fallback when provider limits are hit

### Retrieval metrics look zero despite relevant chunks

- Evaluation now maps retrieved chunk data to expected labels (title/content-aware)
- If values still look low, check expected `documents` labels in [queries.json](queries.json)

### Chroma NotFoundError: collection does not exist

- The index manager now retries with handle refresh on stale collection handles
- If this appears in Streamlit after code updates, restart the app once
- If needed, rebuild index from UI or run `python build_chunk_index.py`

### Duplicate ID errors in vector store

- Index build recreates collection during rebuild
- If needed, remove old test store folders under `data/`

### Slow first run

- Embedding model is downloaded the first time; later runs are faster

### BM25 warnings on very small corpora

- Can occur with tiny test subsets
- Full corpus runs are generally stable

---

## 10) Security notes

- Never commit `.env`
- Rotate keys if exposed
- Keep tokens least-privileged where possible

---

## 11) Typical workflow (recommended)

1. Add PDFs to [ai_rag_papers](ai_rag_papers)
2. Run `python parse_all_pdfs.py`
3. Run one-off query via `python run_llama_pipeline.py --query "..."`
4. Tune retrieval/generation params
5. Benchmark with `python run_evaluation.py`

---

## 12) License and attribution

Use according to your repository/course/license requirements. Third-party model and package licenses apply.