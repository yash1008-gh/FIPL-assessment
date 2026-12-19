# Hybrid Vectorless RAG — ERP Support Ticket Assistant

Pure-Python retrieval and triage system inside `solution/` with zero embeddings, zero vector databases, and zero Neo4j.

## Simplified Architecture (9 Core Modules)

- `config.py` — Primary **Gemini `gemini-3.5-flash-lite`** + automatic fallback **Groq `openai/gpt-oss-120b`** (free host, `$0.00`).
- `schemas.py` — Pydantic v2 contracts matching `data/schema/*.schema.json`.
- `text_utils.py` — Extractors (`error_codes`, `erp_versions`, `config_keys`), tokenizer, prompt-injection & leakage detectors.
- `indexes.py` — Field-weighted Okapi BM25 + 5 inverted attribute indexes + deterministic `kb_index.json` persistence (refuses `practice_tickets.json`).
- `retrieval.py` — 4-level Hierarchical Knowledge Tree (`ROOT -> Module -> Workflow -> Category -> Leaf`), PageIndex-inspired beam navigator, and RRF hybrid ranker (top 3–5 deduplicated sources).
- `llm.py` — Single-call prompt builder + pooled `GeminiGroqClient` with automatic failover.
- `safety.py` — Deterministic R2/R3/R5/R7 guardrails (strict retrieved-only citations & quote grounding, leakage scrubber, calibrated confidence) + Python RBAC (`view`).
- `engine.py` — Prediction pipeline (`TicketAssistant`) + exact `validation/VALIDATION.md` evaluator (optional inter-ticket `--pace-seconds` not counted in latency).
- `cli.py` — Exposes the 4 required CLI commands: `index`, `predict`, `evaluate`, `view`.

## Setup

```bash
pip install -r solution/requirements.txt
cp solution/.env.example solution/.env   # set GEMINI_API_KEY and optional GROQ_API_KEY
```

## Required Commands

```bash
python -m solution index --tickets data/tickets/past_tickets.json
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json --pace-seconds 4.5
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

## Tests

```bash
python -m pytest solution/tests -v -o cache_dir=solution/.pytest_cache
```
