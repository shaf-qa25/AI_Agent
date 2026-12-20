# AICompany — Agentic RAG Knowledge Assistant

An AI-powered knowledge assistant that lets users upload PDF documents, ask questions in natural language, and get context-grounded answers with source citations.

**Live Demo:** https://ai-agent-neon-kappa.vercel.app/

## Features

- PDF document upload and processing.
- Hybrid retrieval using Semantic Search and BM25.
- Reciprocal Rank Fusion (RRF) for combining search results.
- Cross-Encoder Reranking for better relevance.
- Context Compression to reduce unnecessary information.
- Agentic workflows using LangGraph.
- Groq-powered answer generation.
- Answer verification and hallucination guard.
- Real-time streaming responses using SSE.
- Persistent chat history using PostgreSQL.
- Safe handling of API rate limits, timeouts, and connection failures.

## Tech Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI |
| AI Frameworks | LangChain, LangGraph |
| LLM | Groq — GPT-OSS-20B |
| Embeddings | Lightweight 384-dimensional hash embeddings |
| Database | PostgreSQL, pgvector, Neon |
| Retrieval | Semantic Search, BM25, RRF |
| Deployment | Vercel, Render |

## Architecture

```text
User Query
    |
    v
FastAPI + LangGraph
    |
    v
Hybrid Retrieval
(Semantic Search + BM25)
    |
    v
Reciprocal Rank Fusion
    |
    v
Cross-Encoder Reranking
    |
    v
Context Compression
    |
    v
Groq LLM
    |
    v
Answer Verification
    |
    v
Response + Source Citations
    |
    v
Persistent Chat History
```

## Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/shaf-qa25/AI_Agent.git
cd AI_Agent
```

**2. Install backend dependencies**

```bash
uv sync
```

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
DATABASE_URL=your_postgresql_connection_string
AI_LIGHTWEIGHT_MODE=true
```

**3. Run the backend**

```bash
uv run uvicorn api:app --app-dir src --reload
```

**4. Run the frontend**

```bash
cd frontend
npm install
```

Create `frontend/.env`:

```env
VITE_API_URL=http://localhost:8000
```

```bash
npm run dev
```

## Testing

- 11/11 Groq error-handling tests passed.
- 8/8 conversation persistence regression tests passed.
- Tested streaming, chat restoration, and API failure handling.

## Deployment

- Frontend: Vercel
- Backend: Render
- Database: Neon PostgreSQL

## Author

**Shafqa Fatma**

[GitHub](https://github.com/shaf-qa25)

[Live Project](https://ai-agent-neon-kappa.vercel.app/)
