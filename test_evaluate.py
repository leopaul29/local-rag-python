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
    print("ok")


if __name__ == "__main__":
    main()
