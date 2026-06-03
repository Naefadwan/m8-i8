"""Learner-written tests for the RAG pipeline.

Replace each `pytest.fail("Not implemented...")` body with a real test that
uses `assert` statements. The autograder includes an AST meta-check
(test_learner_tests_complete) that verifies (a) at least 3 test functions
exist, (b) each has at least 1 ast.Assert node, and (c) no `pass` body and
no `pytest.fail("Not implemented")` placeholder remain.

Hint: import the functions you want to test from rag_service. The Weaviate
service must be running locally (the autograder workflow brings it up; for
local runs, `docker run` Weaviate first and `python ingest.py`).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rag_service import build_prompt, groundedness_score, retrieve

INSTRUCTION = (
    'Answer the question using only the context. If the context does not '
    'contain the answer, say "I don\'t know."'
)


def test_retrieve_returns_k_or_fewer():
    """retrieve(query, k=N) should return at most N items, each a dict."""
    results = retrieve("how do I rebase a feature branch", k=5)
    assert isinstance(results, list)
    assert len(results) <= 5
    for item in results:
        assert isinstance(item, dict)
        for key in ("doc_id", "title", "answer_text"):
            assert key in item


def test_build_prompt_includes_context():
    """build_prompt(query, contexts) should include all context titles in the
    rendered prompt and the literal string 'Question:' before the query."""
    query = "sample question"
    contexts = [
        {
            "doc_id": f"id{i}",
            "title": f"Title {i}",
            "answer_text": f"answer content {i}",
        }
        for i in range(1, 6)
    ]
    prompt = build_prompt(query, contexts)
    assert INSTRUCTION in prompt
    for i in range(1, 6):
        assert f"[{i}] Title {i}:" in prompt
    assert "Question: sample question" in prompt
    assert prompt.rstrip().endswith("Answer:")


def test_groundedness_zero_for_unrelated_answer():
    """groundedness_score(unrelated_answer, contexts) should be ~ 0.0."""
    contexts = [
        {"answer_text": "the quick brown fox"},
        {"answer_text": "jumps over the lazy dog"},
    ]
    score = groundedness_score("xyzzy plugh quux", contexts)
    assert score <= 0.1
