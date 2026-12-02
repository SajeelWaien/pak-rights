"""Tests for the search_legal_docs wrapper.

We monkey‑patch the underlying RAG function to ensure it is *not* called when the
intent is non‑legal.
"""

import pytest

from app.search_legal_docs import (
    search_legal_docs,
    search_legal_docs_stream,
)

def test_non_legal_skips_rag(monkeypatch):
    # Replace ask_chat with a function that would raise if invoked.
    monkeypatch.setattr(
        "app.rag.ask_chat",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("RAG should not be called")),
    )
    result = search_legal_docs(
        conversation_id="c1",
        question="Hello!",
        model_name="paranine/gpt-oss-120b(high)",
        memory=None,
    )
    # Should return the canned chitchat answer and no sources.
    assert result["answer"].lower().startswith("i'm here to help")
    assert result["sources"] == []


def test_clarification_context_bypasses_single_turn_intent_classifier(monkeypatch):
    def fail_classification(*_args, **_kwargs):
        pytest.fail("Clarification replies should not be classified alone")

    monkeypatch.setattr(
        "app.search_legal_docs.classify_intent",
        fail_classification,
    )
    monkeypatch.setattr(
        "app.search_legal_docs.ask_chat",
        lambda **_kwargs: {"answer": "Legal answer.", "sources": []},
    )

    result = search_legal_docs(
        conversation_id="c1",
        question="yes it was",
        case_context="Original question: I had an accident.",
        answer_guidance="Use the clarification reply.",
    )

    assert result["answer"] == "Legal answer."


def test_streaming_clarification_context_bypasses_intent_classifier(monkeypatch):
    def fail_classification(*_args, **_kwargs):
        pytest.fail("Clarification replies should not be classified alone")

    monkeypatch.setattr(
        "app.search_legal_docs.classify_intent",
        fail_classification,
    )
    monkeypatch.setattr(
        "app.search_legal_docs.ask_stream",
        lambda **_kwargs: iter([
            {"type": "token", "text": "Legal answer."},
            {"type": "sources", "sources": []},
        ]),
    )

    events = list(
        search_legal_docs_stream(
            conversation_id="c1",
            question="yes it was",
            case_context="Original question: I had an accident.",
            answer_guidance="Use the clarification reply.",
        )
    )

    assert events[0] == {"type": "token", "text": "Legal answer."}


def test_streaming_intent_classifier_receives_conversation_memory(monkeypatch):
    memory = object()
    received = {}

    def classify(message, *, model_name, memory):
        received.update(
            message=message,
            model_name=model_name,
            memory=memory,
        )
        return "legal_query"

    monkeypatch.setattr("app.search_legal_docs.classify_intent", classify)
    monkeypatch.setattr(
        "app.search_legal_docs.ask_stream",
        lambda **_kwargs: iter([
            {"type": "token", "text": "Legal answer."},
            {"type": "sources", "sources": []},
        ]),
    )

    list(
        search_legal_docs_stream(
            conversation_id="c1",
            question="What if they refuse?",
            memory=memory,
        )
    )

    assert received == {
        "message": "What if they refuse?",
        "model_name": "paranine/gpt-oss-120b(high)",
        "memory": memory,
    }
