"""Wrapper around the existing RAG functions that adds intent routing.

The public entry points are:

* ``search_legal_docs`` – synchronous version used by the normal ``/chat`` endpoint.
* ``search_legal_docs_stream`` – async generator used by ``/chat/stream``.

Both functions classify standalone messages before retrieval. When clarification
context is present, the message is treated as a continuation of its legal query
instead of being classified without that context. Non-legal standalone messages
receive a canned answer and do not trigger a vector-store lookup.
"""

from __future__ import annotations

from typing import Generator, Literal

from app.intent_classifier import classify_intent
from app.rag import ask_chat, ask_stream

# Simple canned replies for non‑legal intents.
CANNED_RESPONSES = {
    "chitchat": "I'm here to help you know your rights according to Pakistani law. How can I assist you?",
    "out_of_scope": "I can only help with questions about your legal rights. Please ask a question regarding your rights.",
}


def _canned_result(intent: Literal["chitchat", "out_of_scope"]):
    """Return the standard dictionary shape for a canned response."""
    return {"answer": CANNED_RESPONSES[intent], "sources": []}


def search_legal_docs(
    conversation_id: str,
    question: str,
    model_name: str = "paranine/gpt-oss-120b(high)",
    memory=None,
    case_context=None,
    answer_guidance=None,
    brief: bool = False,
) -> dict:
    """Synchronous wrapper that respects intent routing.

    Parameters are passed straight through to ``ask_chat`` when a genuine legal
    query is detected or clarification context is present. For ``chitchat`` and
    ``out_of_scope`` standalone messages a canned answer is returned.
    """
    if case_context or answer_guidance:
        intent = "legal_query"
    else:
        intent = classify_intent(
            question,
            model_name=model_name,
            memory=memory,
        )
    if intent != "legal_query":
        return _canned_result(intent)  # type: ignore[return-value]

    # Legal query – delegate to the existing RAG implementation.
    return ask_chat(
        conversation_id=conversation_id,
        question=question,
        model_name=model_name,
        memory=memory,
        case_context=case_context,
        answer_guidance=answer_guidance,
        brief=brief,
    )


def search_legal_docs_stream(
    conversation_id: str,
    question: str,
    model_name: str = "paranine/gpt-oss-120b(high)",
    memory=None,
    case_context=None,
    answer_guidance=None,
    brief: bool = False,
    whatsapp_format: bool = False,
    intent: Literal["legal_query", "chitchat", "out_of_scope"] | None = None,
) -> Generator[dict, None, None]:
    """Streaming version that yields events compatible with the SSE endpoint.

    For non‑legal intents a single ``token`` event containing the canned answer
    is emitted followed by an empty ``sources`` event.
    """
    if intent is None:
        if case_context or answer_guidance:
            intent = "legal_query"
        else:
            intent = classify_intent(
                question,
                model_name=model_name,
                memory=memory,
            )
    print(f"Intent classified as: {intent}", flush=True)
    if intent != "legal_query":
        # Emit token event
        yield {"type": "token", "text": CANNED_RESPONSES[intent]}
        # Emit empty sources event
        yield {"type": "sources", "sources": []}
        return

    # Legal query – forward the generator from the underlying RAG function.
    yield from ask_stream(
        conversation_id=conversation_id,
        question=question,
        model_name=model_name,
        memory=memory,
        case_context=case_context,
        answer_guidance=answer_guidance,
        brief=brief,
        whatsapp_format=whatsapp_format,
    )
