# Assumptions and Design Decisions

## Dataset
Used Adobe FY2021–FY2024 annual reports and 10-K filings (4 PDFs). The system isn't hardcoded to these — drop any PDF into `./data/`, re-run `ingest.py`, and it picks it up automatically. Year is parsed from the filename, so `adobe-fy2025-10k.pdf` would just work.

## Why hybrid retrieval
Pure vector search misses exact terms like "ARR", "FY2023", "EBITDA" — these are keywords that don't embed well. BM25 catches them. FAISS catches meaning. Combining both with Reciprocal Rank Fusion gives better coverage than either alone.

## Year filtering
The same metric appears in multiple reports with different values — Adobe restated Digital Media ARR from $13.97B (FY2022 report) to $13.26B (FY2023 report) due to currency adjustments. Without filtering by year, these collide and the wrong figure gets returned. When a query mentions a specific fiscal year, retrieval is scoped to that year's documents only.

## Cross-year comparison
For trend or comparison queries ("revenue growth", "compare FY2022 vs FY2023"), the system generates one sub-query per fiscal year, each with its own year filter. This is already built and working — no special tooling needed.

## Why not approximate indexes (HNSW/IVF)
The corpus is under 3000 chunks. Approximate indexes trade recall for speed — that's the wrong tradeoff at this scale. Exact search is both faster and lossless here.

## Embeddings
Using `all-MiniLM-L6-v2` locally. Avoids API costs and latency on every query. On a small financial corpus the quality gap vs OpenAI embeddings is small enough to not matter.

## Query decomposition
Not every question needs decomposition. A question like "What was revenue in FY2023?" is a single lookup — decomposing it just adds latency. An LLM classifier decides per query: if it spans multiple distinct sections (full risk factor list, strategic priorities across the business), it decomposes into focused sub-questions. Otherwise it goes straight to retrieval.

## Dot-leader cleaning
PDF tables use fill dots: `Total revenue.......... 21,505`. Those dots become BM25 tokens and drown out the actual numbers. Stripping sequences of 2+ dots at ingest time fixed retrieval for financial statement pages.

## Reranker
The single biggest quality improvement. FAISS + BM25 return 40+ candidates, many noisy. A cross-encoder (`ms-marco-MiniLM-L-6-v2`) re-scores all pairs against the query and keeps the top 6. Runs locally, no API cost.

## Confidence gate
For single-fact queries, if nothing relevant was retrieved the system returns "not available" rather than making something up. Skipped for multi-topic queries since partial answers are still useful there.

## Evaluation
Built 15 Q&A pairs from the actual documents with known ground-truth answers. LLM-as-judge scores each answer for faithfulness (is it grounded in what was retrieved?) and relevance (does it match the expected answer?). Run with `python evaluation/evaluate.py`.

## What was intentionally left out
- Conversational memory — these are one-shot leadership questions, not a chatbot
- Hierarchical chunking — overkill for 4 documents

## How this could evolve into a fully autonomous agent
The natural next step is converting the current pipeline into **Agentic RAG** — where the RAG system is no longer the entire product but becomes one tool that an agent can call.

Concretely: `InsightChain` gets wrapped as a `search_documents` tool. The agent then orchestrates it alongside other tools — `web_search` for competitor data or macro context not in the documents, `calculate` for financial ratios, etc. For open-ended strategic questions like "Should we prioritise Document Cloud or Creative Cloud investment in FY2025?", the agent decides which tools to call, in what order, and keeps going until it has enough evidence to answer — rather than doing one retrieval pass and stopping.

The current design makes this transition straightforward: `InsightChain` is already self-contained and returns structured output, so wrapping it as a LangGraph tool is mostly plumbing.
