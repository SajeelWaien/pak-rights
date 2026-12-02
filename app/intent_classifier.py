"""Intent classification utilities for the legal‑assistant.

Provides a lightweight wrapper around the LLM that decides whether a user
message is a genuine legal query, simple chitchat, or out‑of‑scope. The
function returns one of the literal strings ``legal_query``, ``chitchat`` or
``out_of_scope``.
"""

from __future__ import annotations

from typing import Literal

from app.config import get_llm

# Default model used throughout the system – the same one the RAG flow uses.
DEFAULT_MODEL = "paranine/gpt-oss-120b(high)"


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
) -> Literal["legal_query", "chitchat", "out_of_scope"]:
    """Classify *message* into one of three intent buckets.

    The classification is performed by a single‑turn LLM call. The prompt asks
    the model to return **only** the category name.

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

    # Heuristic: treat messages that look like greetings or small talk as chitchat.
    chitchat_markers = [
        "hi", "hello", "hey", "good morning", "good evening", "thanks", "thank you",
        "bye", "good night", "how are you", "what's up", "nice to meet",
    ]
    if any(marker in lowered for marker in chitchat_markers):
        return "chitchat"

    # Heuristic: if the message contains a typical question word, treat it as a
    # potential legal query. This covers many everyday situations (e.g., accidents,
    # injuries, disputes) that may not contain explicit legal terminology.
    # If needed, defer to the LLM for final confirmation.
    question_words = ["what", "how", "when", "where", "why", "which", "who"]
    if any(q in lowered.split() for q in question_words):
        # Likely a legal query – defer to the LLM for final confirmation.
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
