# LegalGPT — Safe Multilingual RAG for Indian Law

[![Python CI](https://github.com/Vignesh253/legalgpt/actions/workflows/ci.yml/badge.svg)](https://github.com/Vignesh253/legalgpt/actions/workflows/ci.yml)

A retrieval-augmented generation (RAG) system that answers questions about
Indian legal documents (IPC, Constitution, Motor Vehicles Act, etc.) in
**English, Hindi, and Tamil**, with a safety layer that guards against
hallucinated citations and false-premise questions.

> ⚠️ This project is for informational/educational purposes only and does
> not constitute legal advice.

## Architecture

The system runs in two phases:

### Phase 1 — Knowledge Retrieval

```mermaid
flowchart TD
    PDF["Legal PDFs\n(IPC, Constitution, MVA)"] --> ING["PDF Ingestion\n(pdfplumber)"]
    ING --> CHK["Section-Aware Chunking"]
    CHK --> EMB["Embeddings\n(intfloat/multilingual-e5-large)"]
    EMB --> FAISS["FAISS Vector Index\n(HNSW / IVF)"]
    CHK --> BM25["BM25 Keyword Index"]
    FAISS --> RRF["Hybrid Retrieval\n(Reciprocal Rank Fusion)"]
    BM25 --> RRF
```

### Phase 2 — Safe Answer Generation

```mermaid
flowchart LR
    Q["User Query\n(EN / HI / TA)"] --> LANG["Language Detection\n& Translation"]
    LANG --> PLAN["Planner Agent\n(Intent / Act / Section)"]
    PLAN --> HYB["Hybrid Retrieval"]
    HYB --> RERANK["Cross-Encoder Reranker\n(BAAI/bge-reranker-v2-m3)"]
    RERANK --> LLM["LLM Generation\n(Groq)"]
    LLM --> SAFE["Safety Layer:\nFalse-Premise · Self-Reflection\nFaithfulness Judge · Citation Check"]
    SAFE --> ANS["Verified Answer + Sources"]
```

See [`docs/architecture.png`](docs/architecture.png) for the full visual diagram.

## Project structure

```
legalgpt-rag/
├── README.md
├── requirements.txt
├── .env.example
├── main.py                  # CLI entry point / demo runner
├── src/
│   ├── config.py             # Settings, model names, env loading
│   ├── language.py           # Language detection & translation
│   ├── pdf_ingestion.py       # PDF discovery + text extraction
│   ├── chunking.py            # Section-aware smart chunking
│   ├── indexing.py            # Embeddings + FAISS + BM25 index build
│   ├── retrieval.py           # Hybrid retrieval + reranking
│   ├── llm_agents.py          # Generator, judge, planner, guardrails
│   └── pipeline.py            # End-to-end query_pipeline orchestration
├── tests/
│   └── test_queries.py        # Sample multilingual test queries
└── docs/
    └── architecture.png       # Architecture diagram
```

## Setup

```bash
git clone https://github.com/Vignesh253/legalgpt.git
cd legalgpt
pip install -r requirements.txt
cp .env.example .env    # then add your own GROQ_API_KEY
```

> **Architecture & Motivation Presentation:** [View Presentation PDF](https://drive.google.com/file/d/1M_FSP85_e7vT7iOePs8EE-Aqk063VEK6/view?usp=sharing)

**Never commit a real API key.** `.env` is git-ignored; `config.py` reads
the key from the environment via `python-dotenv`.

## Usage

Place your source PDFs in a local `data/` folder (or point `DATA_DIRS` in
`.env` at wherever they live), then run:

```bash
python main.py
```

This builds the index from the configured PDFs and runs the sample
multilingual queries in `tests/test_queries.py`, printing the answer,
sources, faithfulness flag, and any unverified section references for
each one.

To ask a single ad-hoc question:

```bash
python main.py --query "What is the punishment for murder under IPC?"
```

## Key design choices

- **Hybrid retrieval (dense + BM25, fused with RRF)** — dense embeddings
  capture semantic similarity across languages; BM25 catches exact
  section-number / keyword matches that embeddings sometimes miss.
- **Section-aware chunking** — chunks are split on legal section/article
  boundaries where possible, not just fixed token windows, so a chunk
  doesn't cut a provision in half.
- **Cross-encoder reranking** — a stronger, slower model reranks a small
  candidate set for precision after the fast hybrid retrieval gets recall.
- **Safety layer** — every answer passes through:
  - a **false-premise guardrail** that detects leading/loaded questions
    ("isn't murder punishable by 5 years, right?") and corrects them
    using the retrieved context instead of confirming the false premise,
  - a **self-reflection pass** that asks a second model call to check
    and, if needed, rewrite the answer for grounding,
  - a **faithfulness judge** that flags answers not supported by context,
  - **numerical verification** that cross-checks every cited section/
    article number against the retrieved text and flags unverified ones.

## Known limitations / next steps

- Retrieval quality depends on PDF text extraction quality; scanned PDFs
  need OCR (not currently included).
- The faithfulness judge and self-reflection module are LLM-based checks,
  not formal verification — they reduce but do not eliminate hallucination
  risk. Treat `numeric_risk` and `suspicious_numbers` as signals to review,
  not guarantees.
- No persistence layer yet — the index is rebuilt in memory on each run.
  For production use, cache embeddings/index to disk.
