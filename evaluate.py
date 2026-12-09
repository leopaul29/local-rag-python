"""Phase 6 - measure the RAG instead of eyeballing it.

An eval set is a JSONL file, one question per line:

    {"question": "年次有給休暇は何日？", "sources": ["就業規則.pdf"], "answer_contains": ["10日"]}
    {"question": "What is the parking fee?", "unanswerable": true}

- `sources`: strings that must appear in a relevant chunk's label or path,
  e.g. "就業規則.pdf" or "第8条". A chunk matches if it contains ANY of them.
- `answer_contains`: strings that must ALL appear in the generated answer
  (case-insensitive). Only checked with --answers.
- `unanswerable`: the documents do not cover it. Retrieval passes when no
  chunk clears min_score; generation passes when the model says not found.

Retrieval metrics need no LLM and are deterministic, so run them after
every change to chunking, embedding model, top_k or min_score.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from store import SearchHit

NOT_FOUND_MARKER = "not found in the documents"


@dataclass
class Case:
    question: str
    sources: list[str] = field(default_factory=list)
    answer_contains: list[str] = field(default_factory=list)
    unanswerable: bool = False


@dataclass
class Result:
    question: str
    unanswerable: bool
    rank: int | None  # 1-based rank of the first relevant chunk
    retrieval_ok: bool
    top_score: float | None
    answer: str | None = None
    answer_ok: bool | None = None
    cited: bool | None = None
    labels: list[str] = field(default_factory=list)


def load_cases(path: Path) -> list[Case]:
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            raw = json.loads(line)
            case = Case(**raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: invalid case: {exc}") from None
        if not case.unanswerable and not case.sources:
            raise ValueError(f"{path}:{number}: needs 'sources' or 'unanswerable'")
        cases.append(case)
    if not cases:
        raise ValueError(f"{path} contains no case")
    return cases


def first_relevant_rank(case: Case, hits: list[SearchHit]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        haystack = f"{hit.chunk.label()} {hit.chunk.key}"
        if any(source in haystack for source in case.sources):
            return rank
    return None


def score_retrieval(case: Case, hits: list[SearchHit]) -> Result:
    rank = None if case.unanswerable else first_relevant_rank(case, hits)
    return Result(
        question=case.question,
        unanswerable=case.unanswerable,
        rank=rank,
        # An unanswerable question should retrieve nothing: anything it
        # returns is noise the LLM may be tempted to answer from.
        retrieval_ok=not hits if case.unanswerable else rank is not None,
        top_score=hits[0].score if hits else None,
        labels=[h.chunk.label() for h in hits],
    )


def score_answer(case: Case, result: Result, answer: str) -> None:
    text = answer.lower()
    said_not_found = NOT_FOUND_MARKER in text
    result.answer = answer
    if case.unanswerable:
        result.answer_ok = said_not_found
        result.cited = None
    else:
        result.answer_ok = not said_not_found and all(
            expected.lower() in text for expected in case.answer_contains
        )
        result.cited = "[" in answer and "]" in answer


def summarize(results: list[Result]) -> dict:
    answerable = [r for r in results if not r.unanswerable]
    unanswerable = [r for r in results if r.unanswerable]

    def rate(items: list, ok) -> float | None:
        return round(sum(1 for i in items if ok(i)) / len(items), 3) if items else None

    summary = {
        "cases": len(results),
        "hit_rate": rate(answerable, lambda r: r.rank is not None),
        "mrr": round(sum(1 / r.rank for r in answerable if r.rank) / len(answerable), 3)
        if answerable
        else None,
        "rejection_rate": rate(unanswerable, lambda r: r.retrieval_ok),
    }
    judged = [r for r in results if r.answer_ok is not None]
    if judged:
        summary["answer_accuracy"] = rate(
            [r for r in judged if not r.unanswerable], lambda r: r.answer_ok
        )
        summary["abstention_rate"] = rate(
            [r for r in judged if r.unanswerable], lambda r: r.answer_ok
        )
        summary["citation_rate"] = rate(
            [r for r in judged if not r.unanswerable], lambda r: r.cited
        )
    return summary
