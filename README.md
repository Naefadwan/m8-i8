# Module 8 Integration — RAG Service

## Overview

This project is a small retrieval-augmented generation (RAG) service over a technical Q&A corpus stored in Weaviate. For each user question, the pipeline hybrid-retrieves the top five posts, builds a fixed instruction prompt from their `answer_text` fields, runs `google/flan-t5-base` with greedy decoding, and returns the answer together with the retrieved contexts and prompt. An evaluation harness scores keyword recall on answerable questions, abstention on borderline questions, and a stopword-stripped token-overlap **groundedness** metric on both row classes.

## Setup

1. Create and activate the project virtual environment (if you have not already):

   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Start Weaviate on port 8080 and confirm it is ready:

   ```bash
   docker run -d --name weaviate-int \
     -p 8080:8080 \
     -e DEFAULT_VECTORIZER_MODULE=none \
     -e ENABLE_MODULES= \
     -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
     semitechnologies/weaviate:1.24.10

   curl http://localhost:8080/v1/.well-known/ready   # expect HTTP 200
   ```

3. Ingest the corpus once (idempotent):

   ```bash
   ./venv/bin/python ingest.py
   ```

   Or the equivalent one-liner:

   ```bash
   ./venv/bin/python -c "from index_helpers import index_corpus_if_needed; from sentence_transformers import SentenceTransformer; import weaviate; index_corpus_if_needed(weaviate.Client('http://localhost:8080'), 'data/corpus.jsonl', SentenceTransformer('all-MiniLM-L6-v2'))"
   ```

4. Run tests:

   ```bash
   ./venv/bin/pytest tests/ -v
   ```

## How to run it

From the repo root with the venv active and Weaviate running:

```python
from rag_service import rag_pipeline

result = rag_pipeline("how do I rebase a feature branch", k=5)
```

The returned dict has four keys:

| Key | Description |
|-----|-------------|
| `query` | The input question |
| `answer` | Model output from flan-t5-base |
| `contexts` | List of up to five dicts: `doc_id`, `title`, `answer_text` |
| `prompt` | Full prompt sent to the generator |

Full eval over `data/rag_eval.jsonl`:

```python
from rag_service import evaluate_rag
metrics = evaluate_rag("data/rag_eval.jsonl")
```

## Eval output

Headline metrics from `evaluate_rag("data/rag_eval.jsonl")` on this machine:

| Metric | Value |
|--------|-------|
| `answer_keyword_recall_main` | 0.0 |
| `borderline_abstain_rate` | 0.6 |
| `mean_groundedness_main` | 0.6333 |
| `mean_groundedness_borderline` | 0.8667 |

Example **answerable** row (`single_fact`, row 8) — correct abstention phrase, zero groundedness, no keywords matched:

```json
{
  "row_index": 8,
  "difficulty": "single_fact",
  "question": "What Dijkstra paper number is referenced as the original source for the FORTRAN ENTRY statement discussion?",
  "answer": "I don't know.",
  "groundedness": 0.0,
  "matched_keywords": []
}
```

Example **borderline** row (row 26) — correctly abstained via `ABSTAIN_PHRASES`:

```json
{
  "row_index": 26,
  "difficulty": "borderline",
  "question": "What does the corpus say about the precise battery life impact of using OsmandMapCreator for offline vector maps?",
  "answer": "I don't know.",
  "groundedness": 0.6667,
  "abstained": true
}
```

## Known limitations

1. **`answer_keyword_recall_main` baseline is near zero (~0.00–0.10).** Under the canonical abstention prompt and `flan-t5-base`, the generator rarely emits the eval set’s expected technical keywords even when retrieval surfaces relevant posts. That low recall reflects generator behavior, not necessarily broken retrieval.

2. **512-token input ceiling.** Prompts are truncated at 512 tokenizer tokens; long titles plus five 80-token `answer_text` slices can crowd out tail context before generation.

3. **`groundedness_score` ignores paraphrase.** Overlap is literal token intersection after stopword removal; a correct paraphrase with no shared content words scores low, while a short hallucination that reuses context tokens can score high.

4. **English-only stopwords.** `STOPWORDS` is a fixed English list; non-English answers or corpus tokens are not handled specially.

5. **CPU latency.** `flan-t5-base` is loaded once at import, but a full 30-row `evaluate_rag` run still takes on the order of one minute on CPU.

## License

Educational use only. See [LICENSE](LICENSE). Corpus: CC BY-SA in [ATTRIBUTION.md](ATTRIBUTION.md) and `data/LICENSE`.
