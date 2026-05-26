# NASA Mission Intelligence Chat

A production-style **Retrieval-Augmented Generation (RAG)** system that lets you ask plain-English questions about NASA's Apollo 11, Apollo 13, and Challenger missions and receive accurate, source-grounded answers — with real-time quality evaluation built in.

> Built as the capstone project for *Udacity — Course 2: Large Language Models and Retrieval-Augmented Generation*.  
> **Passed with full marks.** Mentor verdict: *"Well-structured, solid understanding of embeddings, retrieval workflows, context construction, and evaluation methodologies."*

---

## Table of Contents

- [Learning Objectives](#learning-objectives)
- [Learning Path](#learning-path)
- [Solution Architecture](#solution-architecture)
- [Data Sources](#data-sources)
- [Evaluation Results](#evaluation-results)
- [Strengths of the Solution](#strengths-of-the-solution)
- [Possible Next Steps](#possible-next-steps)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)

---

## Learning Objectives

By building this project, the following skills were developed end-to-end:

| Skill | What was practised |
|---|---|
| **Embedding pipelines** | Chunking documents, generating OpenAI embeddings, persisting to a vector DB |
| **Vector databases** | ChromaDB — collection management, metadata filtering, similarity search |
| **RAG retrieval** | Semantic search, top-k retrieval, context construction for LLMs |
| **LLM integration** | OpenAI Chat Completions API, system prompt engineering, conversation history |
| **RAG evaluation** | RAGAS framework — faithfulness, response relevancy, BLEU, ROUGE |
| **Web interfaces** | Streamlit — interactive chat UI, real-time metric display, session state |
| **Software engineering** | Modular Python architecture, CLI design, error handling, batch processing |

---

## Learning Path

The project follows a five-phase build sequence, each file unlocking the next.

### Phase 1 — Core Infrastructure

#### 1. LLM Client (`llm_client.py`) — *~2–3 hours*

The starting point: connect to the OpenAI API and give the model its identity.

- Define a strict grounding system prompt (NASA expert, no hallucinations)
- Manage multi-turn conversation history (`role` + `content` per message)
- Tune model parameters (temperature, max tokens, model selection)

#### 2. RAG Client (`rag_client.py`) — *~3–4 hours*

The retrieval engine: find the right documents before the LLM ever sees a question.

- Discover and connect to ChromaDB backends
- Embed the user query and run semantic similarity search
- Auto-detect mission from query text and apply metadata filters
- Format retrieved chunks into a clean, attributed context string

#### 3. Embedding Pipeline (`embedding_pipeline.py`) — *~6–8 hours*

The foundation: transform raw NASA text files into a searchable vector database.

- Implement sentence-boundary-aware text chunking with configurable `chunk_size` and `chunk_overlap`
- Call the OpenAI embeddings API (`text-embedding-3-small`) for each chunk
- Store chunks, vectors, and rich metadata in ChromaDB
- Build a full CLI (`--data-path`, `--stats-only`, `--update-mode skip|update|replace`)

### Phase 2 — Evaluation and Interface

#### 4. RAGAS Evaluator (`ragas_evaluator.py`) — *~2–3 hours*

Measure quality automatically — no manual answer checking needed.

- Integrate the RAGAS framework with LangChain wrappers
- Compute **Response Relevancy** and **Faithfulness** (LLM-based) plus **BLEU** and **ROUGE** (reference-based)
- Return a structured score dictionary per (question, answer, context) triple
- Handle async evaluation safely; graceful fallback on failures

#### 5. Chat Application (`chat.py`) — *~4–5 hours*

The finished product: bring all components together in a live web interface.

- Streamlit sidebar: auto-discover backends, select collection, configure model and top-k, toggle evaluation
- On each query: retrieve → construct context → call LLM → display answer → score with RAGAS
- Show metric values and progress bars in real-time alongside the answer
- Maintain session state for conversation history, last scores, and last retrieved contexts

---

## Solution Architecture

```
User Question
      │
      ▼
┌─────────────────┐     embeds query      ┌──────────────────────┐
│   RAG Client    │ ────────────────────► │  ChromaDB            │
│  rag_client.py  │ ◄──── top-k chunks ── │  (19,359 chunks)     │
└────────┬────────┘                       └──────────────────────┘
         │  context string + history
         ▼
┌─────────────────┐
│   LLM Client    │ ──── OpenAI Chat Completions API ───► Answer
│  llm_client.py  │
└────────┬────────┘
         │  (question, answer, context)
         ▼
┌─────────────────┐
│ RAGAS Evaluator │ ──► Faithfulness / Relevancy / BLEU / ROUGE
│ragas_evaluator.py│
└─────────────────┘
         │
         ▼
  Streamlit UI (chat.py)
```

### Component Details

**Embedding Pipeline**  
Raw `.txt` files are split into overlapping chunks (default: 500 chars, 100-char overlap) with sentence-boundary awareness. Each chunk is embedded with `text-embedding-3-small` and stored with metadata: `source`, `mission`, `data_type`, `document_category`, `chunk_index`.

**RAG Client**  
Accepts a user question, embeds it, and queries ChromaDB for the top 15 most similar chunks. Mission name is auto-detected from the query and used as a metadata filter to prevent cross-mission confusion. Long chunks are truncated to 1,500 characters each to prevent any single source dominating the context.

**LLM Client**  
Uses a strict grounding prompt: the model must answer *only* from the retrieved context, never supplement with training knowledge, and explicitly acknowledge when information is missing. Context is injected as a second system message; full conversation history is maintained across turns.

**RAGAS Evaluator**  
Each answer is scored on four metrics. Faithfulness and Response Relevancy use an LLM-as-judge approach; BLEU and ROUGE compare against reference answers from `evaluation_dataset.txt`.

**Chat Application**  
Streamlit frontend with a sidebar for all configuration. Each response cycle: retrieve → format → generate → evaluate → display, with metric progress bars updating live after every answer.

---

## Data Sources

| Mission | Files | Contents |
|---|---|---|
| Apollo 11 | 6 | PAO transcript, technical transcript, command module transcript, flight plan, NASA archive document, mission report |
| Apollo 13 | 3 | Command module, PAO, and technical transcripts |
| Challenger | 3 | STS-51L audio transcript segments (107, 108, 109) |

**Total:** 12 text files → **19,359 overlapping chunks** indexed in ChromaDB.

---

## Evaluation Results

Evaluation was run across 8 questions spanning six categories: mission overview, emergency/crisis, disaster analysis, crew, technical, and timeline.

**Threshold for SUFFICIENT:** Faithfulness ≥ 0.5 AND Response Relevancy ≥ 0.5

| # | Category | Mission | Faithfulness | Relevancy | BLEU | ROUGE | Verdict |
|---|---|---|---|---|---|---|---|
| Q1 | Mission Overview | Apollo 11 | 0.50 | 1.00 | 0.127 | 0.339 | SUFFICIENT |
| Q2 | Emergency / Crisis | Apollo 13 | 1.00 | 0.97 | 0.026 | 0.140 | SUFFICIENT |
| Q3 | Disaster Analysis | Challenger | 1.00 | 0.94 | 0.009 | 0.130 | SUFFICIENT |
| Q4 | Crew | Apollo 11 | 1.00 | 0.90 | 0.069 | 0.235 | SUFFICIENT |
| Q5 | Technical | Apollo 13 | 0.75 | 0.88 | 0.161 | 0.333 | SUFFICIENT |
| Q6 | Timeline | Apollo 11 | 0.50 | 0.59 | 0.041 | 0.224 | SUFFICIENT |
| Q7 | Crew | Challenger | 1.00 | 1.00 | 0.009 | 0.349 | SUFFICIENT |
| Q8 | Technical | Apollo 11 | 1.00 | 0.64 | 0.035 | 0.147 | SUFFICIENT |

**Overall: 8/8 SUFFICIENT**

| Metric | Average |
|---|---|
| Faithfulness | **0.84** |
| Response Relevancy | **0.87** |
| BLEU | 0.059 |
| ROUGE | 0.237 |

---

## Strengths of the Solution

**1. Hallucination prevention by design**  
The system prompt explicitly forbids the LLM from using its training knowledge. If retrieved context does not contain the answer, the model says so. Faithfulness of 1.0 on 6 of 8 questions confirms this is working.

**2. Auto mission filtering**  
The RAG client auto-detects the target mission from the query text and applies a ChromaDB metadata filter. This prevents Apollo 13 context from leaking into an Apollo 11 answer — a subtle but important correctness concern in multi-corpus RAG.

**3. Full corpus coverage with targeted retrieval**  
All three missions are in a single ChromaDB collection (19,359 chunks), enabling cross-mission comparative queries when needed, while metadata filtering keeps single-mission queries precise.

**4. Real-time quality feedback**  
RAGAS scores are displayed in the Streamlit sidebar after every answer, giving the user immediate visibility into answer quality without any separate evaluation step.

**5. Rich metadata**  
Every chunk stores mission, data type, document category, source filename, and chunk position. This supports both targeted retrieval and clear source attribution in answers.

**6. Production-grade CLI for the pipeline**  
The embedding pipeline is driven entirely by CLI flags (`--data-path`, `--chroma-dir`, `--collection-name`, `--chunk-size`, `--update-mode`, `--stats-only`), making it easy to re-run, re-tune, and inspect without touching the code.

---

## Possible Next Steps

| Enhancement | Description |
|---|---|
| **Hybrid search** | Combine semantic (vector) search with BM25 keyword search for better recall on rare proper nouns (crew names, technical codes) |
| **Expanded corpus** | Add the Rogers Commission Report to the Challenger corpus — the current transcripts do not contain the O-ring root-cause analysis |
| **Embedding cache** | Skip re-embedding unchanged documents in `replace` mode to reduce OpenAI API costs on large collections |
| **Structured mission summaries** | Add human-written summary documents per mission to improve faithfulness on overview questions (Q1, Q6 scored 0.5) |
| **Re-ranking** | Add a cross-encoder re-ranking step after initial retrieval to promote the most relevant chunks before context assembly |
| **Query expansion** | Automatically expand ambiguous queries with synonyms or mission-specific terminology before embedding |
| **Custom RAGAS metrics** | Implement domain-specific metrics (e.g., citation accuracy, timeline consistency) beyond the standard RAGAS set |
| **Streaming responses** | Stream LLM output token-by-token in Streamlit for a more responsive chat experience |
| **Multi-modal support** | Index mission photographs and audio spectrograms alongside text documents |
| **Containerisation & deployment** | Package as a Docker container and deploy to a cloud platform with authentication and rate limiting |

---

## Getting Started

### Prerequisites

- Python 3.8+
- An OpenAI API key

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set your OpenAI API key
export OPENAI_API_KEY="your-api-key-here"
```

### Run the Embedding Pipeline

```bash
# Process all NASA documents and build the ChromaDB collection
python embedding_pipeline.py --openai-key $OPENAI_API_KEY --data-path .

# Inspect the collection without processing
python embedding_pipeline.py --openai-key $OPENAI_API_KEY --stats-only
```

### Launch the Chat Interface

```bash
streamlit run chat.py
```

Then open `http://localhost:8501`, enter your API key in the sidebar, and start asking questions.

### Run Batch Evaluation

```bash
python run_eval.py
```

---

## Project Structure

```
├── chat.py                  # Streamlit chat application
├── embedding_pipeline.py    # Document processing and ChromaDB ingestion
├── llm_client.py            # OpenAI Chat Completions wrapper
├── rag_client.py            # Semantic retrieval from ChromaDB
├── ragas_evaluator.py       # RAGAS + BLEU/ROUGE evaluation
├── run_eval.py              # Batch evaluation runner
├── evaluation_dataset.txt   # 8 reference questions and answers
├── requirements.txt         # Python dependencies
├── apollo11/                # Apollo 11 source documents (6 files)
├── apollo13/                # Apollo 13 source documents (3 files)
├── challenger/              # Challenger source documents (3 files)
└── chroma_db_openai/        # Persisted ChromaDB collection
```

---

*Built by Oliver Vogelgesang — Udacity Generative AI Nanodegree, 2025.*
