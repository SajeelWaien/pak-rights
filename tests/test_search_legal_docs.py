"""Tests for the search_legal_docs wrapper.

We monkey‑patch the underlying RAG function to ensure it is *not* called when the
intent is non‑legal.
"""

import pytest

from app.search_legal_docs import search_legal_docs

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
