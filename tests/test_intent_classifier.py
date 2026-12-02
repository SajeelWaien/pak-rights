"""Tests for the intent classifier wrapper."""

from app.intent_classifier import classify_intent

def test_classify_chitchat():
    assert classify_intent("Hi there!") == "chitchat"

def test_classify_out_of_scope():
    assert classify_intent("What's the weather in London?") == "out_of_scope"

def test_classify_legal_query():
    assert classify_intent("What is the penalty for theft under Pakistani law?") == "legal_query"
