"""Offline check of the eval scoring: python test_evaluate.py"""

import json
import tempfile
from pathlib import Path

import evaluate
from chunker import Chunk
from store import SearchHit


def hit(source: str, score: float, section: str = "") -> SearchHit:
    return SearchHit(Chunk(id=0, source=source, page=1, text="", key=source, section=section), score)


def main() -> None:
    case = evaluate.Case("q", sources=["rules.pdf"], answer_contains=["10 days"])
    hits = [hit("other.pdf", 0.9), hit("rules.pdf", 0.8, "Art. 8")]

    r = evaluate.score_retrieval(case, hits)
    assert r.rank == 2 and r.retrieval_ok
    evaluate.score_answer(case, r, "You get 10 Days [2].")
    assert r.answer_ok and r.cited
    evaluate.score_answer(case, r, "Not found in the documents.")
    assert not r.answer_ok

    miss = evaluate.score_retrieval(case, [hit("other.pdf", 0.9)])
    assert miss.rank is None and not miss.retrieval_ok

    none_case = evaluate.Case("q2", unanswerable=True)
    assert evaluate.score_retrieval(none_case, []).retrieval_ok
    noisy = evaluate.score_retrieval(none_case, hits)
    assert not noisy.retrieval_ok
    evaluate.score_answer(none_case, noisy, "Not found in the documents.")
    assert noisy.answer_ok

    s = evaluate.summarize([r, miss, noisy])
    assert s["hit_rate"] == 0.5 and s["mrr"] == 0.25 and s["rejection_rate"] == 0.0, s

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "q.jsonl"
        path.write_text("# comment\n" + json.dumps({"question": "x", "sources": ["a"]}) + "\n")
        assert len(evaluate.load_cases(path)) == 1
        path.write_text(json.dumps({"question": "x"}) + "\n")
        try:
            evaluate.load_cases(path)
            raise AssertionError("case without sources must be rejected")
        except ValueError:
            pass
    # LLM judge, with a fake chat function
    assert evaluate.parse_verdict('Sure:\n```json\n{"correct": true, "faithful": false, "reason": "x"}\n```')["faithful"] is False
    for bad in ("no json here", '{"correct": "yes", "faithful": true}'):
        try:
            evaluate.parse_verdict(bad)
            raise AssertionError(f"must reject {bad!r}")
        except ValueError:
            pass

    seen = []

    def fake_chat(messages):
        seen.append(messages[1]["content"])
        return '{"correct": true, "faithful": true, "reason": "matches"}'

    judged = evaluate.score_retrieval(case, hits)
    evaluate.score_answer(case, judged, "10 days [2]")
    evaluate.judge_answer(fake_chat, case, judged, hits)
    assert judged.judge_correct and judged.judge_faithful
    assert "Must mention: 10 days" in seen[0] and "rules.pdf" in seen[0]

    broken = evaluate.score_retrieval(case, hits)
    evaluate.score_answer(case, broken, "10 days")
    evaluate.judge_answer(lambda m: "I think it is fine", case, broken, hits)
    assert broken.judge_correct is None and broken.judge_reason.startswith("judge error")

    evaluate.judge_answer(fake_chat, none_case, noisy, hits)
    assert noisy.judge_correct is None and len(seen) == 1  # unanswerable: not judged

    s = evaluate.summarize([judged, broken, noisy])
    assert s["judge_correct_rate"] == 1.0 and s["judge_errors"] == 1, s
    print("ok")


if __name__ == "__main__":
    main()
