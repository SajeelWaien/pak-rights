"""Tests for the intent classifier wrapper."""

from types import SimpleNamespace
from unittest.mock import patch

from app.intent_classifier import classify_intent

def test_classify_chitchat():
    assert classify_intent("Hi there!") == "chitchat"

def test_classify_out_of_scope():
    assert classify_intent("What's the weather in London?") == "out_of_scope"

def test_classify_legal_query():
    assert classify_intent("What is the penalty for theft under Pakistani law?") == "legal_query"


def test_classify_short_reply_using_recent_conversation():
    prompts = []

    class FakeLLM:
        def complete(self, prompt):
            prompts.append(prompt)
            return SimpleNamespace(text="legal_query")

    memory = SimpleNamespace(
        get_all=lambda: [
            SimpleNamespace(
                role=SimpleNamespace(value="assistant"),
                content="Was the accident a road traffic accident?",
            )
        ]
    )

    with patch("app.intent_classifier.get_llm", return_value=FakeLLM()):
        intent = classify_intent("Yes it was", memory=memory)

    assert intent == "legal_query"
    assert "Was the accident a road traffic accident?" in prompts[0]
    assert "Latest user message: \"\"\"Yes it was\"\"\"" in prompts[0]


def test_which_is_not_mistaken_for_the_hi_greeting_marker():
    class FakeLLM:
        def complete(self, _prompt):
            return SimpleNamespace(text="legal_query")

    with patch("app.intent_classifier.get_llm", return_value=FakeLLM()):
        assert classify_intent("Which province's law applies?") == "legal_query"
