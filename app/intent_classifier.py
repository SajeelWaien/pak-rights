"""Intent classification utilities for the legal‑assistant.

Provides a lightweight wrapper around the LLM that decides whether a user
message is a genuine legal query, simple chitchat, or out‑of‑scope. The
function returns one of the literal strings ``legal_query``, ``chitchat`` or
``out_of_scope``.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from app.config import get_llm

# Default model used throughout the system – the same one the RAG flow uses.
DEFAULT_MODEL = "paranine/gpt-oss-120b(high)"
logger = logging.getLogger(__name__)


def _recent_conversation_context(memory: Any) -> str | None:
    if memory is None:
        return None

    try:
        messages = memory.get_all()
    except Exception:
        logger.exception("Could not read chat history for intent classification")
        return None

    lines = []
    for message in messages[-6:]:
        role = getattr(message, "role", None)
        role_value = getattr(role, "value", str(role or "")).lower()
        content = getattr(message, "content", None)
        if (
            role_value not in {"user", "assistant"}
            or not isinstance(content, str)
            or not content.strip()
        ):
            continue
        lines.append(f"{role_value}: {content.strip()[:1200]}")

    return "\n".join(lines) or None


def _llm_text(llm: object, prompt: str) -> str:
    """Safely extract the generated text from an LLM ``complete`` call.

    Mirrors the helper used in ``app.clarification`` so behaviour stays
    consistent across the codebase.
    """
    response = llm.complete(prompt)  # type: ignore[attr-defined]
    text = getattr(response, "text", None)
    if text is None:
        text = str(response)
    return text


def classify_intent(
    message: str,
    model_name: str = DEFAULT_MODEL,
    memory: Any = None,
) -> Literal["legal_query", "chitchat", "out_of_scope"]:
    """Classify *message* into one of three intent buckets.

    When recent conversation history is available, the classifier uses it to
    interpret short replies and follow-up questions. The model returns only the
    category name.

    If the model's response cannot be parsed, the function falls back to
    ``"legal_query"`` – this preserves the original behaviour of always
    performing a retrieval.
    """
    # Simple heuristic check before calling the LLM. This avoids unnecessary
    # LLM calls for obvious chitchat or out‑of‑scope messages and guarantees that
    # non‑legal intents never trigger the RAG pipeline.
    cleaned = message.strip()
    lowered = cleaned.lower()
    if not cleaned:
        return "legal_query"
    conversation_context = _recent_conversation_context(memory)

    # Keep obvious standalone greetings cheap, but do not discard context.
    chitchat_messages = {
        "hi", "hi there", "hello", "hello there", "hey", "hey there",
        "good morning", "good evening", "thanks", "thank you", "bye",
        "good night", "how are you", "what's up", "nice to meet",
    }
    normalized_message = " ".join(
        re.sub(r"[^\w\s']", " ", lowered).split()
    )
    if (
        conversation_context is None
        and normalized_message in chitchat_messages
    ):
        return "chitchat"

    # Heuristic: if the message contains a typical question word, treat it as a
    # potential legal query. This covers many everyday situations (e.g., accidents,
    # injuries, disputes) that may not contain explicit legal terminology.
    # If needed, defer to the LLM for final confirmation.
    question_words = ["what", "how", "when", "where", "why", "which", "who"]
    words = set(re.findall(r"\b\w+\b", lowered))
    if conversation_context or any(q in words for q in question_words):
        if conversation_context:
            prompt = (
                "Classify the user's latest message into exactly one category: "
                "legal_query, chitchat, or out_of_scope. Return only the "
                "category name.\n"
                "Use the recent conversation to interpret short replies and "
                "follow-up questions. If the latest message answers a "
                "clarification or continues a legal discussion, classify it as "
                "legal_query. Treat it as chitchat or out_of_scope only when "
                "the latest message is clearly unrelated to the legal matter.\n"
                f"Recent conversation:\n{conversation_context}\n"
                f"Latest user message: \"\"\"{cleaned}\"\"\""
            )
        else:
            prompt = (
                "Classify the following user message into one of these categories: "
                "legal_query, chitchat, out_of_scope. Return only the category name.\n"
                f"Message: \"\"\"{cleaned}\"\"\""
            )
        llm = get_llm(model_name)
        try:
            raw = _llm_text(llm, prompt).strip().lower()
        except Exception:
            return "legal_query"
        for candidate in ("legal_query", "chitchat", "out_of_scope"):
            if raw.startswith(candidate):
                return candidate  # type: ignore[return-value]
        return "legal_query"

    # Default for anything else – treat as out_of_scope to avoid unnecessary RAG.
    return "out_of_scope"
