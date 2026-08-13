"""
NexusDesk - Enterprise B2B SaaS Customer Support Intelligence

Handles customer queries using a RAG knowledge base over product documentation.
Triages high-urgency issues (billing errors, data loss, fraud) to senior
support specialists automatically via an escalation pathway.

Usage:
    python agent.py
    python agent.py --kb-dir docs/          # load custom knowledge base
"""

import argparse
import os
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

SAMPLE_KB = [
    "Product: NexusAPI Platform. Features: REST & GraphQL APIs, real-time webhooks, 99.99% SLA, SOC 2 Type II certified, dedicated CSM for Enterprise tier.",
    "Pricing: Starter $99/mo (1M API calls, 5 seats), Growth $499/mo (10M calls, 20 seats), Enterprise custom (unlimited, SLA guarantee, priority support).",
    "Cancellation: Cancel anytime in Settings > Billing > Cancel Plan. Enterprise contracts require 30-day notice per MSA. Refunds evaluated case-by-case.",
    "Authentication: All API calls require a Bearer token in the Authorization header. Rotate tokens in Settings > API Keys. Tokens expire after 90 days by default.",
    "Webhook failures: Check the webhook delivery log in Settings > Webhooks > Delivery Log. Failed deliveries retry 5 times with exponential backoff (max 24h).",
    "Rate limits: Starter 100 req/s, Growth 1000 req/s, Enterprise custom. Exceeded limits return HTTP 429. Contact support to request a temporary limit increase.",
    "Data security: AES-256 encryption at rest and in transit. SOC 2 Type II certified. GDPR and CCPA compliant. Data residency available on Enterprise.",
    "SLA: Enterprise tier guarantees 99.99% uptime. Downtime credits issued automatically per MSA. Real-time status at status.nexusapi.io.",
]

ESCALATION_KEYWORDS = ["refund", "lawsuit", "furious", "fraud", "broken", "data loss", "cancel account", "charge", "billing error"]


class SupportState(TypedDict):
    messages: Annotated[list, add_messages]
    user_input: str
    retrieved_context: str
    response: str
    escalate: bool


def retrieve_context(state: SupportState) -> SupportState:
    query = state["user_input"]
    if not hasattr(retrieve_context, "vectorstore"):
        texts = getattr(retrieve_context, "kb_texts", SAMPLE_KB)
        splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
        docs_split = splitter.create_documents(texts)
        embeddings = OpenAIEmbeddings()
        retrieve_context.vectorstore = FAISS.from_documents(docs_split, embeddings)

    docs = retrieve_context.vectorstore.similarity_search(query, k=3)
    context = "\n".join(d.page_content for d in docs)
    return {"retrieved_context": context}


def check_escalation(state: SupportState) -> SupportState:
    text = state["user_input"].lower()
    needs_escalation = any(kw in text for kw in ESCALATION_KEYWORDS)
    return {"escalate": needs_escalation}


def generate_response(state: SupportState) -> SupportState:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    conversation = state["messages"][:-1]  # exclude latest user msg

    if state.get("escalate"):
        response_text = "I understand your concern and I want to make sure this gets the attention it deserves. I'm connecting you with a senior support specialist who can resolve this directly. You'll hear back within 2 hours. Your case ID is #" + str(hash(state["user_input"]) % 100000) + "."
    else:
        messages = [
            SystemMessage(content=f"""You are a senior technical support engineer for NexusAPI, an enterprise API platform.
Your tone is professional, precise, and empathetic — you work with engineering teams, not consumers.
Use this knowledge base context to answer accurately:
{state['retrieved_context']}

If you reference a specific setting, include the exact navigation path. If you cannot fully resolve, offer a next step."""),
            *conversation,
            HumanMessage(content=state["user_input"]),
        ]
        response = llm.invoke(messages)
        response_text = response.content

    return {"response": response_text, "messages": [AIMessage(content=response_text)]}


def route_after_escalation_check(state: SupportState) -> Literal["generate", "generate"]:
    return "generate"


def build_graph():
    graph = StateGraph(SupportState)
    graph.add_node("retrieve", retrieve_context)
    graph.add_node("check_escalation", check_escalation)
    graph.add_node("generate", generate_response)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "check_escalation")
    graph.add_edge("check_escalation", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


def load_kb_texts(kb_dir: str | None) -> list[str]:
    if not kb_dir:
        return SAMPLE_KB

    root = Path(kb_dir)
    if not root.is_dir():
        raise ValueError(f"Knowledge base directory does not exist: {kb_dir}")

    texts = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            texts.append(path.read_text(encoding="utf-8"))

    if not texts:
        raise ValueError(f"No .txt or .md files found in knowledge base directory: {kb_dir}")

    return texts


def main():
    parser = argparse.ArgumentParser(description="NexusDesk - Enterprise B2B SaaS Support")
    parser.add_argument("--kb-dir", help="Directory containing .txt or .md support knowledge base files")
    args = parser.parse_args()

    retrieve_context.kb_texts = load_kb_texts(args.kb_dir)
    if hasattr(retrieve_context, "vectorstore"):
        delattr(retrieve_context, "vectorstore")

    agent = build_graph()
    state = {"messages": [], "user_input": "", "retrieved_context": "", "response": "", "escalate": False}

    print("\n🏢 NexusDesk Enterprise Support (NexusAPI Platform)")
    print("Type 'quit' to exit\n")

    while True:
        user_input = input("Customer: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        state["user_input"] = user_input
        state["messages"].append(HumanMessage(content=user_input))
        state = agent.invoke(state)

        escalation_indicator = " [ESCALATED]" if state.get("escalate") else ""
        print(f"\nAgent{escalation_indicator}: {state['response']}\n")


if __name__ == "__main__":
    main()
