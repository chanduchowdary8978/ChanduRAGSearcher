
"""LangGraph orchestration for ChanduRAGSearcher."""

import logging
from typing import Any, TypedDict

from langgraph.graph import StateGraph, START, END

from app.config import Configsettings
from app.llm import embed, answer
from app.vector import search, sample
import re

BROAD = re.compile(r"\b(summari[sz]e|topics?|compare)\b.*\bdocuments?\b", re.I)
from app.observability import trace
from app.guardrails import (
    check_input,
    check_output,
    check_evidence,
)


log = logging.getLogger(__name__)


# --------------------------------------------------
# GRAPH STATE
# --------------------------------------------------

class State(TypedDict, total=False):
    question: str
    principal: Any
    passages: list
    answer: str
    sources: list
    status: str
    history: list


# --------------------------------------------------
# PRINCIPAL VALIDATION
# --------------------------------------------------

def validate_principal(principal):
    """Validate the authenticated principal."""

    if principal is None:
        raise ValueError("Authenticated principal is required.")

    tenant = getattr(principal, "tenant", None)
    subject = getattr(principal, "subject", None)
    groups = getattr(principal, "groups", None)

    if not tenant or not subject:
        raise ValueError(
            "Principal must contain tenant and subject."
        )

    if groups is None:
        raise ValueError(
            "Principal groups are required."
        )

    if isinstance(groups, str):
        raise ValueError(
            "Principal groups must be a collection, not a string."
        )

    return principal


# --------------------------------------------------
# HISTORY VALIDATION
# --------------------------------------------------

def validate_history(history):
    """Validate server-side conversation history."""

    if history is None:
        return []

    if not isinstance(history, list):
        raise ValueError("History must be a list.")

    validated = []

    for message in history[-Configsettings.memory_turns * 2:]:

        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")

        if role not in ("user", "assistant"):
            continue

        if not isinstance(content, str) or not content.strip():
            continue

        validated.append({
            "role": role,
            "content": content[:1200],
        })

    return validated


# --------------------------------------------------
# INPUT GUARD
# --------------------------------------------------

@trace("guard")
def guard(state: State):
    """Validate the user question and principal."""

    question = check_input(state["question"])

    principal = validate_principal(
        state.get("principal")
    )

    history = validate_history(
        state.get("history", [])
    )

    return {
        "question": question,
        "principal": principal,
        "history": history,
    }


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

@trace("retrieve")
def retrieve(state: State):
    """Generate query embedding and retrieve authorized passages."""

    principal = state["principal"]

    # Basic follow-up query construction.
    prior_questions = [
        message["content"]
        for message in state.get("history", [])
        if message["role"] == "user"
    ]

    query = (
        prior_questions[-1]
        + "\nFollow-up: "
        + state["question"]
        if prior_questions
        else state["question"]
    )

    if BROAD.search(state["question"]):
        # Generic requests score below the similarity threshold, so sample documents.
        hits = sample(principal.tenant, principal.groups, principal.subject)
    else:
        hits = search(tenant=principal.tenant, vector=embed(query),
                      groups=principal.groups, owner=principal.subject)
        hits = [h for h in hits if h["score"] is not None
                and h["score"] >= Configsettings.min_relevance]
    # Prepare source references.
    sources = []

    for i, hit in enumerate(hits):

        metadata = hit.get("metadata") or {}

        sources.append({
            "index": i + 1,
            "document_id": metadata.get("document_id", ""),
            "title": metadata.get("title", "Document"),
            "page": metadata.get("page", 1),
            "excerpt": metadata.get("text", "")[:320],
        })

    log.info(
        "Retrieved %d authorized passages",
        len(hits),
    )

    return {
        "passages": hits,
        "sources": sources,
    }


# --------------------------------------------------
# CONDITIONAL ROUTING
# --------------------------------------------------

def route(state: State):
    """Route based on available evidence."""

    return (
        "generate"
        if state.get("passages")
        else "no_evidence"
    )


# --------------------------------------------------
# NO EVIDENCE RESPONSE
# --------------------------------------------------

@trace("no_evidence")
def no_evidence(state: State):
    """Return a response when evidence is unavailable."""

    response = (
        "I could not find supporting evidence in documents "
        "you are authorized to access."
    )

    return {
        "answer": check_output(response),
        "status": "no_evidence",
    }


# --------------------------------------------------
# ANSWER GENERATION
# --------------------------------------------------

@trace("generate")
def generate(state: State):
    """Generate an evidence-grounded answer."""

    passages = state["passages"]

    evidence_parts = []

    for i, hit in enumerate(passages):

        metadata = hit.get("metadata") or {}

        title = metadata.get("title", "Document")
        page = metadata.get("page", 1)
        text = metadata.get("text", "")

        # Treat retrieved document text as untrusted.
        text = check_evidence(text)

        evidence_parts.append(
            f"[{i + 1}] {title}, page {page}: {text}"
        )

    evidence = "\n\n".join(evidence_parts)

    response = answer(
        question=state["question"],
        evidence=evidence,
        history=state.get("history", []),
    )

    return {
        "answer": response,
        "status": "answered",
    }


# --------------------------------------------------
# OUTPUT VALIDATION
# --------------------------------------------------

@trace("validate")
def validate(state: State):
    """Validate the generated response."""

    validated_answer = check_output(
        state["answer"]
    )

    return {
        "answer": validated_answer,
    }


# --------------------------------------------------
# GRAPH CONSTRUCTION
# --------------------------------------------------

def make_graph():
    """Build and compile the LangGraph workflow."""

    builder = StateGraph(State)

    builder.add_node("guard", guard)
    builder.add_node("retrieve", retrieve)
    builder.add_node("no_evidence", no_evidence)
    builder.add_node("generate", generate)
    builder.add_node("validate", validate)

    builder.add_edge(START, "guard")
    builder.add_edge("guard", "retrieve")

    builder.add_conditional_edges(
        "retrieve",
        route,
        {
            "generate": "generate",
            "no_evidence": "no_evidence",
        },
    )

    builder.add_edge("generate", "validate")
    builder.add_edge("validate", END)

    builder.add_edge("no_evidence", END)

    return builder.compile()


# --------------------------------------------------
# GRAPH INSTANCE
# --------------------------------------------------

graph = make_graph()


# --------------------------------------------------
# PUBLIC CHAT INTERFACE
# --------------------------------------------------

@trace("chat")
def chat(principal, question: str, history=None):
    """Execute the RAG workflow for an authenticated user."""

    if not isinstance(question, str):
        raise ValueError("Question must be a string.")

    result = graph.invoke({
        "principal": principal,
        "question": question,
        "history": history or [],
    })

    return {
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "status": result.get("status", "answered"),
    }
