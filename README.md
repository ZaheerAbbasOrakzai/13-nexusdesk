# NexusDesk — Enterprise B2B SaaS Customer Support Intelligence

![NexusDesk](thumbnail.jpg)

> RAG-powered support agent for enterprise API platforms — routes technical queries, triages escalations, and responds with precision to engineering teams.

---

## Problem Statement

Enterprise API platforms face a paradox: the customers most likely to churn are engineers who hit friction at 2 AM — rate limit errors, webhook failures, auth confusion — when no human support is available. Generic chatbots fail these users because they lack domain-specific knowledge and can't distinguish a billing complaint from a technical misconfiguration.

## Solution

NexusDesk uses LangGraph to build a stateful RAG support agent that ingests your product's knowledge base, retrieves semantically relevant context per query, detects escalation-worthy language, and responds in the precise technical voice your engineering customers expect.

---

## Architecture

```mermaid
graph LR
    A[Customer Query] --> B[Retrieve Context]
    B --> C[FAISS Vector Search]
    C --> D[Check Escalation Keywords]
    D -->|Escalate| E[Senior Specialist Routing]
    D -->|Resolve| F[RAG Response Generation]
    F --> G[GPT-4o-mini + Context]
    G --> H[Agent Response]
    E --> H
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph (StateGraph) |
| LLM | GPT-4o-mini via LangChain |
| Vector Store | FAISS (in-memory) |
| Embeddings | OpenAI text-embedding-ada-002 |
| KB Ingestion | RecursiveCharacterTextSplitter |
| Environment | python-dotenv |

---

## Features

- **RAG Knowledge Base** — loads from FAISS; supports custom `.txt`/`.md` KB directories
- **Escalation Detection** — keyword-based triage (billing errors, fraud, data loss) with case ID generation
- **Multi-turn Conversation** — maintains message history across session
- **Enterprise Voice** — system prompt tuned for engineering-team audiences
- **Custom KB Loading** — `--kb-dir` flag ingests any directory of support docs

---

## Installation

```bash
git clone https://github.com/your-username/13-nexusdesk
cd 13-nexusdesk
pip install -r requirements.txt
cp .env.example .env
# Add your OPENAI_API_KEY to .env
```

---

## Configuration

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | ✅ | OpenAI API key |

---

## Usage

```bash
# Default mode (uses built-in NexusAPI knowledge base)
python agent.py

# Load a custom knowledge base directory
python agent.py --kb-dir ./docs/
```

**Example session:**
```
🏢 NexusDesk Enterprise Support (NexusAPI Platform)
Type 'quit' to exit

Customer: Our webhooks stopped delivering 2 hours ago. All events are failing.
Agent: Check the webhook delivery log in Settings > Webhooks > Delivery Log.
Failed deliveries retry 5 times with exponential backoff (max 24h). If all
retries failed, the most common causes are: endpoint returning non-2xx,
SSL certificate mismatch, or timeout > 5s. Check your endpoint logs for
those conditions. If the issue persists, contact support with your webhook ID.

Customer: This is causing data loss and we need a refund for this month
Agent [ESCALATED]: I understand your concern and I want to make sure this
gets the attention it deserves. I'm connecting you with a senior support
specialist... Case ID: #47291
```

---

## Escalation Logic

NexusDesk automatically escalates when query text contains:
`refund` · `lawsuit` · `furious` · `fraud` · `broken` · `data loss` · `cancel account` · `charge` · `billing error`

Escalated cases receive a unique case ID and a 2-hour SLA commitment.

---

## Limitations

- Vector store is in-memory (not persistent across restarts)
- Escalation detection is keyword-based, not semantic
- No webhook or ticketing system integration out of the box

---

## Roadmap

- [ ] Persistent vector store (ChromaDB or Pinecone)
- [ ] Semantic escalation detection via classifier
- [ ] Zendesk/Intercom ticket creation on escalation
- [ ] Admin dashboard for KB management

---

## License

MIT License — see [LICENSE](LICENSE)
