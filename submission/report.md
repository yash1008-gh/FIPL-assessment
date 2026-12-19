---
candidate_name: Yash Vardhan Singh
github_repo: "https://github.com/yash1008-gh/FIPL-assessment"
llm_models: ["Google gemini-3.5-flash-lite (triage, classification, grounded solutions), groq's openai/gpt-oss-120b as a fallback"]
embedding_model: "none"
retrieval: "Hybrid vectorless: 4-level knowledge tree + 5 attribute indexes + BM25 + RRF (top 5)"
storage: ["JSON file (solution/index_store/kb_index.json)"]
extensions_built: ["smarter_retrieval", "safety", "cost_speed", "better_testing"]
avg_cost_usd_per_ticket: 0.0004
p95_latency_seconds: 1.95
---
# Report

## 1. Summary
I built a hybrid vectorless RAG converts the KB into tree like json for llm to parse according to the query,

it achieves 100% accuracy here on determining AI solvability and technical routing.

## 2. Architecture

```mermaid
flowchart TD
    A["modules_txt + past_tickets.json"] --> B["indexer.py"]
    B --> C[("kb_index.json")]

    D["Incoming Ticket"] --> E["text_utils.py"]

    E --> F["Attribute Search"]
    E --> G["BM25 Search"]
    E --> H["Tree Search"]

    C --> F
    C --> G
    C --> H

    F --> I["RRF"]
    G --> I
    H --> I

    I --> J["Hybrid Ranker"]
    J --> K["LLM Call"]
    K --> L["Guardrails"]
    L --> M["Prediction JSONL"]
    M --> N["RBAC"]

    N --> O["Client"]
    N --> P["Developer"]
```

Using the 60 tickets and 5 module notes, i created a knowledge base(KB) containing 3 channels of input to the LLM - knowledge tree, BM25, Attribute search, rrf so as to provide enough information to the llm for making a decision as there are too many things in the tickets.

for an incoming ticket all three channels run together, tree search traverses to find modules and tickets with similar cases, it gives points to nodes acc. to similarity,

attribute search retrieves certain ids like error codes, modules,etc.

BM25 matches the words/fields in the ticket with out previous tickets, also giving more weightage to error codes, subject, etc.

RRF gets the rankings of each channel, selects highest one

Entire output is sent to llm whose output goes through guardrails and RBAC before it is displayed.

## 3. How it decides

The 4 channels give their personal scores and they are combined to a single score using a weighted/hybrid ranker which gives 40% weight to BM25, 30% to tree, 20% to attributes and 10% to RRF,

Now for the llm call, the llm decides if the ticket is solvable by AI or not, it checks whether the ticket is clear or not, does it need a developer or not,

if a developer is needed then it is packed in a wrapper which is further processed by guardrails,

The LLM gets the scores and metadata, and answer the questions above.

Before it moves to guardrails and it decides the access control and prevents from prompts injections.

## 4. Finding the right sources

By making my own Knowledge base and using 3 Channels of input (Knowledge tree, attribute indexes, BM25) and their combined ranking (RRF) together to look at every bit of information due to having a small amount of data

## 5. Techniques and why

| Technique | Why | Evidence |
|---|---|---|
| 3-channel hybrid vectorless retrieval + RRF | Better for structured and limited data like this| 11.9 ms p95 (only these channels not llm call); 0.9333 citation hit rate. |
| RBAC + regex logic | For Ensuring access control and privacy without prompting | Passed all checks. |
| Single-call Gemini Flash-Lite + Groq fallback | Reduces latency and cost compared to reasoning models | 100% under 15s, $0.0004 per ticket |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 0.6667 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.9333 |
| avg_cost_usd_per_ticket | 0.0004 |

wrongs:

1. T-20019 - cited out of KB issue

It was not present in the KB but it was still cited to T-10006 by llm because there were many words that were matching the ticket.

Future Fix - Add an extra clause in prompt to check for low scored tickets by determining a threshold and to not put all of importance one matching words int these conditions

2. T-20004 — Marked clear when info was missing

Here, since the error code was matching, the llm put too much importance on it and forgot that info is missing here.

Future fix - Another call of small and cheap llm or a regex detector for certain keywords that indicate missing info to the ticket description

3. T-20005 — Found the right ticket, but didn't cite it

Description was very vague and it had not error code.

Future Fix - Ask for clarification by first running either a regex or a small llm on it at first instance.

## 7. Limitations and next steps

1. No Embeddings: Word based searching techniques can be very exhauting and inefficient for large amout of data and in real life cases.

2. Fixed Tree: The tree is fixed and for a new module or node it might be needed to be heavily modified, for millions of records or data it is inefficient.

3. Large Data: For a very big amount of data (millions of tickets) this system can become very complicated

1 more week:  I would implement a clarification asking system (for real life cases), add another Vector DB pipeline with Open Knowledge format for ingesting and dealing with larger amount of data.


Assumptions: 1. I can only use the limited dataset i was provided.

2. As long as a ticket was cited or its contents were similar to KB, it was solved