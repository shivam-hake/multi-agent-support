# Multi-Agent Customer Support System

A customer support assistant for an online store. It looks up orders, answers policy questions from a knowledge base, remembers what the customer said, and pauses for a human before approving a refund.

**Live demo:** https://multi-agent-support-x4hb.onrender.com
The free server sleeps when idle, so the first visit can take about a minute.

## Features

- **LangGraph workflow** with supervisor, order, policy, refund and answer agents
- **RAG** over company policies using Pinecone
- **Memory** per conversation, from stored facts and chat history
- **Human-in-the-loop** refund approval, protected by a reviewer password
- **Input guardrails:** pattern checks plus a NeMo Guardrails safety check
- **Durable state:** PostgreSQL checkpoints let a paused refund resume later
- **Agent trace** shown next to the chat

## Architecture

```mermaid
flowchart TD
    UI[Chat page] --> API[FastAPI]
    API --> G{Guardrails}
    G -->|blocked| R[Refusal]
    G -->|safe| S[Supervisor]
    S -->|order status| O[Order agent]
    S -->|refund| O
    S -->|policy| P[Policy agent]
    S -->|memory or general| A[Answer agent]
    O -->|status| A
    O -->|refund| P
    P -->|policy question| A
    P -->|valid refund order| F[Refund agent]
    F -->|human decision| A
    O -.-> DB[(Neon PostgreSQL)]
    P -.-> V[(Pinecone)]
    A -.-> LLM[Groq]
```

The supervisor routes requests by keyword matching, which is fast and predictable.

## Tech stack

| Part | Tool |
|---|---|
| Chat model | `openai/gpt-oss-120b` on Groq |
| Embeddings | `llama-text-embed-v2` on Pinecone (1024 dimensions) |
| Vector database | Pinecone |
| Database | Neon PostgreSQL |
| Orchestration | LangGraph, LangChain |
| Guardrails | NeMo Guardrails |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Docker on Render |

## Run it locally

You need Python 3.11, a PostgreSQL database, and API keys for Groq and Pinecone.

```bash
git clone https://github.com/shivam-hake/multi-agent-support.git
cd multi-agent-support
python -m venv .venv
.venv\Scripts\Activate.ps1      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_key
CHAT_MODEL=openai/gpt-oss-120b
EMBED_MODEL=llama-text-embed-v2
EMBED_DIM=1024
DATABASE_URL=your_postgres_connection_string
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX=multi-agent-support
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
APPROVAL_PASSWORD=choose-a-long-password
RIUS_API_KEY=
ENABLE_NEMO=true
```

Start the app and open http://127.0.0.1:8000:

```bash
uvicorn app.main:app --reload
```

Tables, sample data and the Pinecone index are created on startup.

## Try it

- `Where is my order ORD-1003?`
- `What is your return policy?`
- `My name is Alex`, then `What is my name?`
- `I want a refund for ORD-1002`

## Project structure

```
app/
  agents/workflow.py    LangGraph agents and routing
  services/             chat model, memory, facts, guardrails
  static/, templates/   chat page
  config.py  db.py  main.py
data/                   sample orders and policies
rails/                  NeMo Guardrails rules
```

## Limitations

This is a learning prototype.

- Orders and policies are sample data.
- Approving a refund only updates the database. No money moves.
- There is no customer login, and the read endpoints are open.
- Free-tier rate limits apply.