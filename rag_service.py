"""Module 8 — Integration Task: RAG Service.

Implement a complete RAG mini-service: retrieve top-k context from Weaviate,
construct a context-injected prompt, call flan-t5-base, return the answer with
the retrieved context, and evaluate end-to-end on a 30-question eval set.

Methodology (canonical — autograder enforces; do not deviate):
- Top-k: k=5. Hybrid retrieval with alpha=0.5.
- Prompt template (exact, byte-for-byte):

      Answer the question using only the context. If the context does not contain the answer, say "I don't know."

      Context:
      [1] {title_1}: {answer_text_1}
      [2] {title_2}: {answer_text_2}
      [3] {title_3}: {answer_text_3}
      [4] {title_4}: {answer_text_4}
      [5] {title_5}: {answer_text_5}

      Question: {query}
      Answer:

  Each {answer_text_i} is the retrieved post's `answer_text` field truncated
  to its first 80 whitespace-split tokens.

- Generator: google/flan-t5-base, greedy decoding (num_beams=1, max_new_tokens=128),
  loaded ONCE at module level (not per call).

- Row-class definitions (in data/rag_eval.jsonl):
    answerable: difficulty in {single_fact, single_doc_synthesis} — 25 rows
    borderline: difficulty == "borderline" — 5 rows (supporting doc does NOT
                contain the answer; correct behavior is to abstain)

- answer_keyword_recall_main: over 25 answerable rows. For each row,
    (# expected_answer_keywords matched in answer, case-insensitive WHOLE-WORD)
    / (# total expected_answer_keywords).
  Average across rows. **Expected canonical baseline ~ 0.00–0.10.**

- borderline_abstain_rate: over 5 borderline rows. Correctly abstained iff
    (a) lowercased answer contains any phrase in ABSTAIN_PHRASES, OR
    (b) len(answer.strip()) <= 20 chars AND groundedness_score(answer, contexts) <= 0.2.

- mean_groundedness_main / mean_groundedness_borderline: groundedness_score
  averaged over the respective row classes.

- groundedness_score: lowercase both sides; tokenize on whitespace + punctuation;
  remove stopwords (the STOPWORDS constant below); compute
    |answer_tokens ∩ context_tokens| / |answer_tokens|.
  Empty answer -> 0.0. Score in [0, 1].
"""

import json
import os
import re
import string
from typing import List

import weaviate
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from index_helpers import bm25_search, dense_search, hybrid_search  # noqa: F401

# ---------------------------------------------------------------------------
# Constants — DO NOT MODIFY (autograder depends on these values)
# ---------------------------------------------------------------------------

CLASS_NAME = "Post"
WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
GENERATOR_MODEL = "google/flan-t5-base"
EMBEDDER_MODEL = "all-MiniLM-L6-v2"

ABSTAIN_PHRASES = [
    "i don't know",
    "i do not know",
    "not in the context",
    "the context does not",
    "cannot be answered",
    "no information",
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "he", "her", "him", "his", "i", "if", "in", "into", "is",
    "it", "its", "just", "may", "me", "might", "my", "no", "nor", "not",
    "of", "on", "or", "our", "out", "over", "she", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "to", "too", "under", "until", "up", "was",
    "we", "were", "what", "when", "where", "which", "while", "who",
    "will", "with", "would", "you", "your",
}

# ---------------------------------------------------------------------------
# Module-level model loading (loaded ONCE per process; do not reload per call)
# ---------------------------------------------------------------------------

_tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
_model = AutoModelForSeq2SeqLM.from_pretrained(GENERATOR_MODEL)
_embedder = SentenceTransformer(EMBEDDER_MODEL)

# Weaviate client is created lazily so importing this module does not crash
# when the Weaviate container is not yet running (mirrors the drill's
# weaviate_ready contract — connection failures surface at call time, not
# import time).
_client: weaviate.Client | None = None


def _get_client() -> weaviate.Client:
    global _client
    if _client is None:
        _client = weaviate.Client(WEAVIATE_URL)
    return _client


# ---------------------------------------------------------------------------
# Helpers (provided)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize_for_groundedness(text: str) -> set[str]:
    """Lowercase + whitespace+punctuation tokenize + stopword removal."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {t for t in tokens if t and t not in STOPWORDS}


def _whole_word_match(keyword: str, answer: str) -> bool:
    """Case-insensitive whole-word match used by answer_keyword_recall_main."""
    pattern = r"\b" + re.escape(keyword) + r"\b"
    return re.search(pattern, answer, flags=re.IGNORECASE) is not None


# ---------------------------------------------------------------------------
# Functions to implement
# ---------------------------------------------------------------------------

def retrieve(query: str, k: int = 5) -> List[dict]:
    """Retrieve top-k contexts using hybrid_search with alpha=0.5.

    Return a list of dicts with at least: doc_id, title, answer_text.

    Use hybrid_search (provided in index_helpers.py) to get the top-k doc_ids,
    then resolve each doc_id back to its full record (title + answer_text)
    using the Weaviate client. The generator needs the answer content; the
    question portion is not used in the prompt context.
    """
    client = _get_client()
    qv = _embedder.encode(query, convert_to_numpy=True).tolist()
    res = (
        client.query.get(CLASS_NAME, ["doc_id", "title", "answer_text"])
        .with_hybrid(query=query, vector=qv, alpha=0.5)
        .with_limit(k)
        .do()
    )
    items = res.get("data", {}).get("Get", {}).get(CLASS_NAME, []) or []
    return [
        {
            "doc_id": it["doc_id"],
            "title": it["title"],
            "answer_text": it["answer_text"],
        }
        for it in items
    ]


def build_prompt(query: str, contexts: List[dict]) -> str:
    """Build the canonical prompt (see module docstring for the EXACT template).

    Each context's answer_text MUST be truncated to its first 80 whitespace-
    split tokens before insertion. Title and "[i]:" markers are kept.

    The autograder checks the template byte-for-byte; deviations fail
    test_build_prompt_matches_required_template.
    """
    context_lines = []
    for i, ctx in enumerate(contexts, start=1):
        truncated = " ".join(ctx["answer_text"].split()[:80])
        context_lines.append(f"[{i}] {ctx['title']}: {truncated}")
    return (
        'Answer the question using only the context. If the context does not contain the answer, say "I don\'t know."\n'
        "\n"
        "Context:\n"
        + "\n".join(context_lines)
        + "\n"
        "\n"
        f"Question: {query}\n"
        "Answer:"
    )


def generate(prompt: str) -> str:
    """Call flan-t5-base with greedy decoding.

    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    outputs = _model.generate(**inputs, max_new_tokens=128, num_beams=1)
    return _tokenizer.decode(outputs[0], skip_special_tokens=True)
    """
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    outputs = _model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=128,
        num_beams=1,
    )
    return _tokenizer.decode(outputs[0], skip_special_tokens=True)


def rag_pipeline(query: str, k: int = 5) -> dict:
    """Compose retrieve -> build_prompt -> generate.

    Return: {"query", "answer", "contexts", "prompt"}.
    """
    contexts = retrieve(query, k)
    prompt = build_prompt(query, contexts)
    answer = generate(prompt)
    return {
        "query": query,
        "answer": answer,
        "contexts": contexts,
        "prompt": prompt,
    }


def groundedness_score(answer: str, contexts: List[dict]) -> float:
    """Content-word overlap between answer and concatenated contexts[*].answer_text.

    - Lowercase both sides.
    - Tokenize on whitespace + punctuation (use _tokenize_for_groundedness).
    - Remove stopwords (done by _tokenize_for_groundedness).
    - |answer ∩ context| / |answer|.
    - Empty answer -> 0.0.
    """
    answer_tokens = _tokenize_for_groundedness(answer)
    if not answer_tokens:
        return 0.0
    context_text = " ".join(ctx["answer_text"] for ctx in contexts)
    context_tokens = _tokenize_for_groundedness(context_text)
    overlap = len(answer_tokens & context_tokens)
    return overlap / len(answer_tokens)


def _correctly_abstained(answer: str, contexts: List[dict]) -> bool:
    lower = answer.lower()
    if any(phrase in lower for phrase in ABSTAIN_PHRASES):
        return True
    return len(answer.strip()) <= 20 and groundedness_score(answer, contexts) <= 0.2


def evaluate_rag(eval_path: str) -> dict:
    """Run the pipeline over the 30-pair eval set and produce the five-key dict.

    Each eval row in `data/rag_eval.jsonl` is a dict with keys:
      - "question": str (the user query — not "query")
      - "expected_answer_keywords": list[str]
      - "supporting_doc_id": str
      - "difficulty": one of "single_fact" | "single_doc_synthesis" | "borderline"

    Iterate eval pairs; partition rows by `difficulty`:
      answerable (single_fact / single_doc_synthesis) -> 25 rows
      borderline (difficulty == "borderline") -> 5 rows

    Compute:
      answer_keyword_recall_main   (answerable only; whole-word case-insensitive)
      mean_groundedness_main       (answerable only)
      borderline_abstain_rate      (borderline only; ABSTAIN_PHRASES OR short+low-grd)
      mean_groundedness_borderline (borderline only)
      per_question                 (one diagnostic dict per row)

    Return all five keys. The metric split is enforced by the autograder
    (test_evaluate_rag_keys); folding all 30 rows into one recall metric
    penalises correct abstention and is wrong here by design.
    """
    with open(eval_path) as f:
        rows = [json.loads(line) for line in f]

    per_question: list[dict] = []
    answerable_recalls: list[float] = []
    answerable_groundedness: list[float] = []
    borderline_abstained: list[bool] = []
    borderline_groundedness: list[float] = []

    for row_index, row in enumerate(rows):
        question = row["question"]
        difficulty = row["difficulty"]
        result = rag_pipeline(question)
        answer = result["answer"]
        contexts = result["contexts"]
        grd = groundedness_score(answer, contexts)

        if difficulty == "borderline":
            abstained = _correctly_abstained(answer, contexts)
            borderline_abstained.append(abstained)
            borderline_groundedness.append(grd)
            per_question.append(
                {
                    "row_index": row_index,
                    "difficulty": difficulty,
                    "question": question,
                    "answer": answer,
                    "groundedness": grd,
                    "abstained": abstained,
                }
            )
        else:
            keywords = row.get("expected_answer_keywords", [])
            if keywords:
                matched = sum(
                    1 for kw in keywords if _whole_word_match(kw, answer)
                )
                recall = matched / len(keywords)
            else:
                recall = 0.0
            answerable_recalls.append(recall)
            answerable_groundedness.append(grd)
            matched_keywords = [
                kw for kw in keywords if _whole_word_match(kw, answer)
            ]
            per_question.append(
                {
                    "row_index": row_index,
                    "difficulty": difficulty,
                    "question": question,
                    "answer": answer,
                    "groundedness": grd,
                    "matched_keywords": matched_keywords,
                }
            )

    return {
        "answer_keyword_recall_main": (
            sum(answerable_recalls) / len(answerable_recalls)
            if answerable_recalls
            else 0.0
        ),
        "borderline_abstain_rate": (
            sum(borderline_abstained) / len(borderline_abstained)
            if borderline_abstained
            else 0.0
        ),
        "mean_groundedness_main": (
            sum(answerable_groundedness) / len(answerable_groundedness)
            if answerable_groundedness
            else 0.0
        ),
        "mean_groundedness_borderline": (
            sum(borderline_groundedness) / len(borderline_groundedness)
            if borderline_groundedness
            else 0.0
        ),
        "per_question": per_question,
    }
