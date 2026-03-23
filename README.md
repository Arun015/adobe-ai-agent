# Adobe AI Leadership Insight Agent

An AI-powered assistant that answers leadership questions about Adobe's performance using annual reports. Ingests SEC 10-K filings and annual reports, retrieves relevant context with hybrid search, and returns structured reports with cited sources.

## Architecture

```
Query
  → Query Rewriter          (expands abbreviations, normalises fiscal year references)
  → Complexity Classifier   (compound vs. atomic — decides whether to decompose)
  → Hybrid Retrieval        (FAISS dense + BM25 sparse, merged with RRF)
  → Cross-Encoder Rerank    (narrows candidates to top-k before LLM call)
  → Confidence Gate         (returns "not available" on atomic queries if context is insufficient)
  → LLM Answer              (structured report with inline source citations)
```

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Set your API key**

Create a `.env` file in the project root (copy from the provided `.env.example`):

```bash
cp .env.example .env
# then edit .env and fill in your key
```

The `.env.example` file shows which variable to set for each provider:

| Provider | Variable in `.env` |
|---|---|
| OpenAI | `OPENAI_API_KEY=your_key_here` |
| Anthropic | `ANTHROPIC_API_KEY=your_key_here` |
| Azure OpenAI | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION` |

Then edit `config.yaml` to set the matching provider name:

```yaml
llm:
  provider: openai        # or: anthropic, azure_openai
  model_name: gpt-4o
```

Embeddings and reranking run fully locally — no API key needed for those.

**3. Add documents**

PDF files are already included in `./data/` (Adobe FY2021–FY2024 annual reports).
To add new fiscal year reports, drop the PDF into `./data/` and re-run ingestion.

**4. Run ingestion**
```bash
python ingest.py
```

**5. Start the API server**
```bash
python main.py
```

## API Usage

**Health check**
```bash
curl http://localhost:8000/health
```

**Ask a leadership question**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is our current revenue trend?"}'
```

**Example response**
```json
{
  "answer": "## Summary\nAdobe total revenue grew consistently from $15.8B in FY2021 to $21.5B in FY2024.\n\n## Key Findings\n- FY2024: $21,505M (12% YoY growth)\n- FY2023: $19,409M\n- FY2022: $17,606M\n- FY2021: $15,785M\n\n## Supporting Data\n...\n\n## Risks and Concerns\n...\n\n## Recommended Actions\n...",
  "sources": [
    {"file": "adobe-fy2024-annual-report.pdf", "page": 66},
    {"file": "adobe-fy2023-10k.pdf", "page": 64}
  ],
  "confidence": "high"
}
```

**Sample leadership questions**
```bash
# Revenue trend across all fiscal years
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is our current revenue trend?"}'

# Segment performance
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Which segments are underperforming?"}'

# Risk analysis
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What were the key risks highlighted in the FY2023 annual report?"}'

# ARR growth
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is our Digital Media ARR growth over the last three years?"}'
```

## Run Evaluation

Runs 15 curated questions against the agent and scores each answer for faithfulness and relevance using LLM-as-judge. Results are printed as a table to stdout.

```bash
python evaluation/evaluate.py
```

## Run Tests

```bash
pytest tests/ -v
```

Tests requiring the FAISS index are skipped automatically if ingestion has not been run.
Tests requiring an API key are skipped automatically if no key is set.
