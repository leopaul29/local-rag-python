# Local RAG

A minimal, dependency-light RAG over personal documents, running entirely
against a local LLM. No vector database, no framework.

## Setup

```bash
pip install -r requirements.txt

# Pull an embedding model (this is NOT your chat model)
ollama pull bge-m3
```

Drop your files in `./documents/` (`.pdf`, `.docx`, `.txt`, `.md`).

## Run

```bash
python main.py ingest --preview      # build the index, show sample chunks
python main.py ingest                # re-run after adding files (incremental)
python main.py ingest --rebuild      # force re-embedding of everything
python main.py info                  # inspect what was indexed
python main.py search "your question"  # retrieval only — debug here first
python main.py ask "your question"
python main.py chat
python main.py eval eval/questions.jsonl  # score against a labelled set
```

## Adding documents

Drop the file in `documents/` and re-run `python main.py ingest`. Always
pass the **directory**, never a single file — any indexed file missing
from it is treated as deleted and dropped from the index.

Each file is hashed, and only new or modified files are re-embedded.
Deleted files are dropped from the index automatically. The run reports
what it did:

```
12 file(s) unchanged, 1 to embed, 0 removed
```

Everything is re-embedded regardless when the embedding model or backend,
`RAG_PASSAGE_PREFIX`, chunk size or chunk overlap changes — old vectors are
not comparable with new ones. Ingest detects this and says so. It cannot
detect a change to the chunker's code: run `ingest --rebuild` after editing
`chunker.py` or `loaders.py`.

A file that fails to load is skipped and retried on the next run.

## Configuration

Everything is an environment variable, no file editing required.

| Variable | Default | Notes |
|---|---|---|
| `RAG_DOCS_DIR` | `./documents` | Source files |
| `RAG_INDEX_DIR` | `./index` | Generated index |
| `RAG_EMBED_BACKEND` | `ollama` | `ollama`, `openai`, `sentence-transformers` |
| `RAG_EMBED_MODEL` | `bge-m3` | Multilingual, good on French |
| `RAG_EMBED_URL` | `http://localhost:11434/api/embed` | |
| `RAG_LLM_BACKEND` | `ollama` | `openai` for llama.cpp / vLLM / LM Studio |
| `RAG_LLM_MODEL` | `qwen2.5:7b` | |
| `RAG_LLM_URL` | `http://localhost:11434/api/chat` | |
| `RAG_CHUNK_SIZE` | `500` | Characters. Tuned for Japanese — use `1200` for Latin scripts |
| `RAG_CHUNK_OVERLAP` | `80` | Use `180` for Latin scripts |
| `RAG_TOP_K` | `5` | |
| `RAG_MIN_SCORE` | `0.25` | Relevance cutoff — **model-dependent, see below** |

### Non-Ollama server

```bash
export RAG_LLM_BACKEND=openai
export RAG_LLM_URL=http://192.168.1.50:8080/v1/chat/completions
export RAG_EMBED_BACKEND=openai
export RAG_EMBED_URL=http://192.168.1.50:8080/v1/embeddings
```

## Japanese

The loader, chunker and keyword matcher all handle Japanese:

- **Structural chunking.** Documents using `第1条` / `第１条` / `第一条`
  headings are cut one chunk per article, not by character count. `第◯章`
  and `第◯節` become breadcrumbs, so a chunk is labelled
  `第2章 休暇 / 第8条 年次有給休暇`. Markdown headings work the same way.
  Detection is automatic; documents with no headings fall back to
  size-based splitting.
- The heading is included in the embedded text, because 「十日間付与される」
  is ambiguous on its own but not under 「第8条 年次有給休暇」.
- Articles spanning a PDF page break stay in one chunk.
- An article longer than `RAG_CHUNK_SIZE` is split further, with the heading
  repeated on every piece.
- Hard-wrapped lines from Japanese PDFs are rejoined, but never across a
  heading or a list marker.
- Sentences split on `。！？` with no whitespace, keeping `「…」` attached.
- Keyword matching uses character bigrams, since `\w+` would swallow a whole
  clause as a single token and never match.

A chunk's origin appears in citations as
`就業規則.pdf p.3 第2章 休暇 / 第8条 年次有給休暇`.

### Embedding model

`bge-m3` is multilingual and decent on Japanese — the zero-setup default.
Japanese-specialized models score higher on JMTEB:

```bash
pip install sentence-transformers
export RAG_EMBED_BACKEND=sentence-transformers
export RAG_EMBED_MODEL=cl-nagoya/ruri-v3-310m
```

**Ruri requires Japanese prefixes.** Check the exact strings on the model
card and set `RAG_QUERY_PREFIX` / `RAG_PASSAGE_PREFIX` accordingly —
omitting them fails silently and costs real accuracy.

For the e5 family:

```bash
export RAG_EMBED_MODEL=intfloat/multilingual-e5-large
export RAG_EMBED_BACKEND=sentence-transformers
export RAG_QUERY_PREFIX="query: "
export RAG_PASSAGE_PREFIX="passage: "
```

### Calibrate min_score per model

Similarity scores are not comparable across models. e5 and ruri push most
pairs into the 0.7–0.9 range, so the default `0.25` lets everything through
and the threshold does nothing.

Run `search` on a question you know is **not** covered by your documents,
look at the top score, and set `RAG_MIN_SCORE` just above it.

## Tuning

Diagnose with `search`, not `ask`.

| Symptom | Fix |
|---|---|
| Right passages, wrong answer | Generation problem: bigger model, or lower temperature |
| Answer is in your docs but not retrieved | Lower `RAG_MIN_SCORE`, raise `RAG_TOP_K`, or use a bigger embedding model |
| Passages are cut mid-idea | Raise `RAG_CHUNK_SIZE` |
| Irrelevant noise in context | Raise `RAG_MIN_SCORE`, lower `RAG_TOP_K` |
| Fails on names, references, codes | Raise `RAG_KEYWORD_BOOST` |

**Any change to `RAG_EMBED_MODEL` or chunking requires a full re-ingest.**
Vectors from two different models are not comparable. `ingest` does it
for you when a setting changes; use `--rebuild` after a code change.

## Evaluation

Tuning by feel does not tell you whether a change helped or broke three
other questions. Write 20–50 questions about your own documents, with
where the answer lives, and score every change against them.

```bash
cp eval/questions.example.jsonl eval/questions.jsonl   # then edit
python main.py eval eval/questions.jsonl --verbose      # retrieval only, fast
python main.py eval eval/questions.jsonl --answers      # also call the LLM
python main.py eval eval/questions.jsonl --judge        # LLM grades the answers
python main.py eval eval/questions.jsonl --out runs/bge-m3-500.json
```

One JSON object per line:

| Field | Meaning |
|---|---|
| `question` | The question, as a user would ask it |
| `sources` | Strings matched against a chunk's label or path (`就業規則.pdf`, `第8条`). Any one matching makes the chunk relevant |
| `answer_contains` | Strings that must all appear in the answer (case-insensitive). Only with `--answers` |
| `expected_answer` | Reference answer for the LLM judge. Optional: without it, the judge grades against `answer_contains` |
| `unanswerable` | `true` when the documents do not cover it |

Metrics:

| Metric | What it tells you |
|---|---|
| `hit_rate` | Share of answerable questions with a relevant chunk in the top-k |
| `mrr` | Mean of 1/rank of the first relevant chunk — rewards ranking it first |
| `rejection_rate` | Share of unanswerable questions where no chunk cleared `RAG_MIN_SCORE` |
| `answer_accuracy` | Answer contains every `answer_contains` string and is not "not found" |
| `abstention_rate` | Unanswerable questions the model correctly refused |
| `citation_rate` | Answers that cite a passage (`[n]`) |
| `judge_correct_rate` | `--judge`: answer states the same facts as the reference, whatever the wording |
| `faithfulness_rate` | `--judge`: every claim is supported by the retrieved passages (catches hallucination) |
| `judge_errors` | Judge replies that were not valid JSON; left out of the two rates above |

`hit_rate` and `rejection_rate` pull against each other through
`RAG_MIN_SCORE`: include a few unanswerable questions, or the eval will
happily push the threshold to zero. `--out` saves the config with the
scores, so two runs can be compared side by side. Keep the eval set
outside `documents/`.

`answer_contains` is a string match: keep expected strings short and
factual (`10日`, `30 days`), not full sentences. `--judge` handles
paraphrases and other languages, at the cost of one more LLM call per
question.

### Judge model

By default the judge is the chat model, run at temperature 0. A model
grading its own answers is lenient with them, and a 7B model is a weak
grader. Point the judge at a different, larger model when you can:

```bash
export RAG_JUDGE_MODEL=qwen2.5:32b          # same server, bigger model
# or another server entirely:
export RAG_JUDGE_BACKEND=openai
export RAG_JUDGE_URL=https://api.example.com/v1/chat/completions
export RAG_JUDGE_API_KEY=...
```

A remote judge sends your questions and retrieved passages to that server.
Spot-check a few verdicts with `--verbose` before trusting the rate.

## Where to go next

- **Reranking** — retrieve 20, rerank with a cross-encoder, keep 5. Biggest
  single quality gain once the basics work.
- **Conversational memory** — rewrite follow-up questions into standalone
  ones before retrieving, otherwise "and for the second one?" retrieves nothing.
- **Scale** — past ~100k chunks, swap `store.py` for `sqlite-vec` or FAISS.
  Nothing else in the codebase changes.
