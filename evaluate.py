"""Phase 6 - measure the RAG instead of eyeballing it.

An eval set is a JSONL file, one question per line:

    {"question": "年次有給休暇は何日？", "sources": ["就業規則.pdf"], "answer_contains": ["10日"]}
    {"question": "What is the parking fee?", "unanswerable": true}

- `sources`: strings that must appear in a relevant chunk's label or path,
  e.g. "就業規則.pdf" or "第8条". A chunk matches if it contains ANY of them.
- `answer_contains`: strings that must ALL appear in the generated answer
  (case-insensitive). Only checked with --answers.
- `expected_answer`: a reference answer for the LLM judge (--judge). Optional:
  without it the judge grades against `answer_contains`.
- `unanswerable`: the documents do not cover it. Retrieval passes when no
  chunk clears min_score; generation passes when the model says not found.

Retrieval metrics need no LLM and are deterministic, so run them after
every change to chunking, embedding model, top_k or min_score.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from retriever import format_context
from store import SearchHit

NOT_FOUND_MARKER = "not found in the documents"


@dataclass
class Case:
    question: str
    sources: list[str] = field(default_factory=list)
    answer_contains: list[str] = field(default_factory=list)
    expected_answer: str = ""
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
    judge_correct: bool | None = None
    judge_faithful: bool | None = None
    judge_reason: str | None = None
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


JUDGE_PROMPT = """You grade answers produced by a document question-answering system.

You receive the question, a reference answer, the context passages the
system retrieved, and the system's answer. Judge two things independently:

- correct: the answer states the same facts as the reference. Wording,
  language and extra detail do not matter; a missing or contradicting key
  fact does. An answer that says it cannot find the information is NOT correct.
- faithful: every claim in the answer is supported by the context passages.
  A claim that is true but absent from the passages is NOT faithful.
  An answer that declines to answer is faithful.

Reply with JSON only, no other text:
{"correct": true|false, "faithful": true|false, "reason": "<one sentence>"}"""

JUDGE_TEMPLATE = """Question: {question}

Reference answer: {reference}

Context passages:

{context}

---

System answer: {answer}"""

Chat = Callable[[list[dict]], str]


def parse_verdict(reply: str) -> dict:
    """Pull the JSON verdict out of a reply that may wrap it in prose or a
    code fence. Small local models rarely return bare JSON."""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON in judge reply: {reply[:200]!r}")
    verdict = json.loads(match.group(0))
    if not isinstance(verdict.get("correct"), bool) or not isinstance(
        verdict.get("faithful"), bool
    ):
        raise ValueError(f"judge verdict lacks booleans: {verdict}")
    return verdict


def judge_answer(chat: Chat, case: Case, result: Result, hits: list[SearchHit]) -> None:
    """Grade an answerable case with an LLM. Unanswerable cases are left to
    the deterministic abstention check, which needs no judge."""
    if case.unanswerable or result.answer is None:
        return
    reference = case.expected_answer or "Must mention: " + ", ".join(case.answer_contains)
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {
            "role": "user",
            "content": JUDGE_TEMPLATE.format(
                question=case.question,
                reference=reference,
                context=format_context(hits) or "(none retrieved)",
                answer=result.answer,
            ),
        },
    ]
    try:
        verdict = parse_verdict(chat(messages))
    except ValueError as exc:
        # One malformed reply must not abort a 50-question run; it is
        # reported and left out of the judge rates.
        result.judge_reason = f"judge error: {exc}"
        return
    result.judge_correct = verdict["correct"]
    result.judge_faithful = verdict["faithful"]
    result.judge_reason = str(verdict.get("reason", ""))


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
    judged_llm = [r for r in results if r.judge_correct is not None]
    if judged_llm:
        summary["judge_correct_rate"] = rate(judged_llm, lambda r: r.judge_correct)
        summary["faithfulness_rate"] = rate(judged_llm, lambda r: r.judge_faithful)
        summary["judge_errors"] = sum(
            1 for r in results if (r.judge_reason or "").startswith("judge error")
        )
    return summary
