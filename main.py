#!/usr/bin/env python3
"""Command line entry point for the local RAG.

Usage:
    python main.py ingest --docs ./documents
    python main.py search "your question"     # retrieval only, for debugging
    python main.py ask "your question"
    python main.py chat
    python main.py info
    python main.py eval eval/questions.jsonl [--answers] [--judge] [--out run.json]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from chunker import Chunk, chunk_documents
from config import CONFIG, Config
from embedder import Embedder
from generator import Generator
from loaders import iter_document_paths, load_file
from retriever import Retriever
from store import VectorStore


# --- Commands --------------------------------------------------------------


def cmd_ingest(config: Config, args: argparse.Namespace) -> int:
    """Embed only the files that are new or changed since the last ingest.

    Each file is hashed; its chunks and vectors are kept as long as the hash
    and the index settings are unchanged. Deleted files are dropped.
    """
    docs_dir = Path(args.docs) if args.docs else config.docs_dir
    print(f"Reading documents from {docs_dir.resolve()}")

    paths = {p.relative_to(docs_dir).as_posix(): p for p in iter_document_paths(docs_dir)}
    if not paths:
        print("No readable document found. Supported: .pdf .docx .txt .md")
        return 1
    hashes = {key: file_hash(path) for key, path in paths.items()}

    settings = index_settings(config)
    old = _load_reusable_index(config, settings, rebuild=args.rebuild)
    old_files = old.meta.get("files", {}) if old else {}

    unchanged = {k for k, h in hashes.items() if old_files.get(k) == h}
    to_embed = sorted(set(hashes) - unchanged)
    removed = sorted(set(old_files) - set(hashes))
    print(f"{len(unchanged)} file(s) unchanged, {len(to_embed)} to embed, {len(removed)} removed")
    if old and not to_embed and not removed:
        print("Index is up to date.")
        return 0

    new_chunks: list[Chunk] = []
    files = {k: hashes[k] for k in unchanged}
    for key in to_embed:
        try:
            chunks = chunk_documents(
                load_file(paths[key]), config.chunk_size, config.chunk_overlap, key=key
            )
        except Exception as exc:  # one broken file is not fatal; retried next run
            print(f"  failed to read {key}: {exc}")
            continue
        new_chunks += chunks
        files[key] = hashes[key]
    print(f"Produced {len(new_chunks)} new chunks")
    if args.preview:
        for chunk in new_chunks[:3]:
            print(f"\n--- {chunk.label()} ---\n{chunk.text[:400]}...")
        print()

    kept = [i for i, c in enumerate(old.chunks) if c.key in unchanged] if old else []
    chunks = [old.chunks[i] for i in kept] + new_chunks
    if not chunks:
        print("No text could be extracted from any document.")
        return 1

    parts = [old.vectors[kept]] if kept else []
    if new_chunks:
        print(f"Embedding with '{config.embed_model}' ({config.embed_backend})")
        parts.append(Embedder(config).embed_documents([c.text for c in new_chunks]))
    vectors = np.vstack(parts)
    for index, chunk in enumerate(chunks):
        chunk.id = index

    meta = {
        **settings,
        "files": files,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    VectorStore(chunks, vectors, meta).save(config.index_dir)
    print(f"Index saved to {config.index_dir.resolve()} ({len(chunks)} chunks)")
    return 0


def cmd_search(config: Config, args: argparse.Namespace) -> int:
    """Retrieval only. If the answer is not in these passages, the LLM
    cannot possibly produce it. Always debug here first."""
    retriever = _build_retriever(config)
    hits = retriever.retrieve(args.question, top_k=args.top_k)

    if not hits:
        print("No chunk passed the relevance threshold. Try lowering RAG_MIN_SCORE.")
        return 1

    for index, hit in enumerate(hits, start=1):
        print(f"\n[{index}] {hit.chunk.label()}  (score {hit.score:.3f})")
        print(hit.chunk.text[:600])
    return 0


def cmd_ask(config: Config, args: argparse.Namespace) -> int:
    retriever = _build_retriever(config)
    generator = Generator(config)

    hits = retriever.retrieve(args.question)
    answer = generator.answer(args.question, hits)

    print(f"\n{answer}\n")
    if hits:
        print("Sources:")
        for index, hit in enumerate(hits, start=1):
            print(f"  [{index}] {hit.chunk.label()}  (score {hit.score:.3f})")
    return 0


def cmd_chat(config: Config, args: argparse.Namespace) -> int:
    """Interactive loop. Each question is retrieved independently, so
    follow-up questions must be self-contained."""
    retriever = _build_retriever(config)
    generator = Generator(config)
    print("Ask a question, or type 'exit' to quit.\n")

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if not question:
            continue

        hits = retriever.retrieve(question)
        print(f"\n{generator.answer(question, hits)}\n")
        for index, hit in enumerate(hits, start=1):
            print(f"  [{index}] {hit.chunk.label()}  ({hit.score:.3f})")
        print()


def cmd_info(config: Config, args: argparse.Namespace) -> int:
    store = VectorStore.load(config.index_dir)
    print(store.describe())
    print(f"\nLLM        : {config.llm_model} ({config.llm_backend})")
    print(f"LLM URL    : {config.llm_url}")
    print(f"top_k      : {config.top_k}   min_score: {config.min_score}")
    return 0


def cmd_eval(config: Config, args: argparse.Namespace) -> int:
    """Score retrieval (and optionally answers) against a labelled set."""
    import evaluate

    cases = evaluate.load_cases(Path(args.cases))
    retriever = _build_retriever(config)
    args.answers = args.answers or args.judge
    generator = Generator(config) if args.answers else None
    judge = Generator(_judge_config(config)) if args.judge else None

    results = []
    for case in cases:
        hits = retriever.retrieve(case.question, top_k=args.top_k)
        result = evaluate.score_retrieval(case, hits)
        if generator:
            evaluate.score_answer(case, result, generator.answer(case.question, hits))
        if judge:
            evaluate.judge_answer(judge._chat, case, result, hits)
        results.append(result)

        status = "ok  " if result.retrieval_ok else "MISS"
        if result.answer_ok is not None:
            status += " ans:" + ("ok  " if result.answer_ok else "FAIL")
        if result.judge_correct is not None:
            status += " judge:" + ("ok  " if result.judge_correct else "FAIL")
            status += "" if result.judge_faithful else " UNFAITHFUL"
        detail = "unanswerable" if case.unanswerable else f"rank {result.rank or '-'}"
        top = f"{result.top_score:.3f}" if result.top_score is not None else "-"
        print(f"{status}  {detail:<12} top {top}  {case.question[:70]}")
        if not result.retrieval_ok and args.verbose:
            for label in result.labels:
                print(f"        got: {label}")
        if result.judge_reason and args.verbose:
            print(f"        judge: {result.judge_reason}")

    summary = evaluate.summarize(results)
    print("\n" + "\n".join(f"{k:<18}: {v}" for k, v in summary.items()))

    if args.out:
        run = {
            "config": {
                "embed_model": config.embed_model,
                "llm_model": config.llm_model if args.answers else None,
                "judge_model": _judge_config(config).llm_model if args.judge else None,
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
                "top_k": args.top_k or config.top_k,
                "min_score": config.min_score,
                "keyword_boost": config.keyword_boost,
            },
            "summary": summary,
            "results": [vars(r) for r in results],
        }
        Path(args.out).write_text(
            json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nRun saved to {args.out}")
    return 0


# --- Helpers ---------------------------------------------------------------


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_settings(config: Config) -> dict:
    """Everything that changes the stored vectors. If any of it differs from
    the index on disk, old vectors are not comparable and must be redone.
    Chunker code changes are not detected: use --rebuild after editing it."""
    return {
        "embed_model": config.embed_model,
        "embed_backend": config.embed_backend,
        "passage_prefix": config.passage_prefix,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
    }


def _load_reusable_index(
    config: Config, settings: dict, rebuild: bool
) -> VectorStore | None:
    """The index on disk, if its vectors can be reused; None otherwise."""
    if rebuild:
        print("--rebuild: re-embedding everything.")
        return None
    try:
        store = VectorStore.load(config.index_dir)
    except FileNotFoundError:
        return None
    changed = [k for k, v in settings.items() if store.meta.get(k, "") != v]
    if changed:
        print(f"Index settings changed ({', '.join(changed)}): re-embedding everything.")
        return None
    if "files" not in store.meta:
        print("Index has no file hashes (built by an older version): re-embedding everything.")
        return None
    return store


def _judge_config(config: Config) -> Config:
    """The chat config with the judge's overrides, at temperature 0 so the
    same answer gets the same grade on every run."""
    return dataclasses.replace(
        config,
        llm_backend=config.judge_backend or config.llm_backend,
        llm_model=config.judge_model or config.llm_model,
        llm_url=config.judge_url or config.llm_url,
        llm_api_key=config.judge_api_key or config.llm_api_key,
        llm_temperature=0.0,
    )


def _build_retriever(config: Config) -> Retriever:
    store = VectorStore.load(config.index_dir)
    indexed_model = store.meta.get("embed_model")
    if indexed_model and indexed_model != config.embed_model:
        # Vectors from two different models are not comparable at all
        print(
            f"WARNING: index was built with '{indexed_model}' but config uses "
            f"'{config.embed_model}'. Re-run ingest.",
            file=sys.stderr,
        )
    return Retriever(config, store, Embedder(config))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local RAG over personal documents")
    parser.add_argument(
        "--debug", action="store_true", help="Print the full traceback on error"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Build the index from documents")
    ingest.add_argument("--docs", help="Documents directory")
    ingest.add_argument(
        "--preview", action="store_true", help="Print the first chunks produced"
    )
    ingest.add_argument(
        "--rebuild", action="store_true", help="Re-embed every file, ignoring the index"
    )
    ingest.set_defaults(func=cmd_ingest)

    search = subparsers.add_parser("search", help="Show retrieved passages only")
    search.add_argument("question")
    search.add_argument("--top-k", type=int, default=None)
    search.set_defaults(func=cmd_search)

    ask = subparsers.add_parser("ask", help="Ask a single question")
    ask.add_argument("question")
    ask.set_defaults(func=cmd_ask)

    chat = subparsers.add_parser("chat", help="Interactive question loop")
    chat.set_defaults(func=cmd_chat)

    info = subparsers.add_parser("info", help="Describe the current index")
    info.set_defaults(func=cmd_info)

    evaluation = subparsers.add_parser("eval", help="Score against a labelled set")
    evaluation.add_argument("cases", help="JSONL file of questions")
    evaluation.add_argument(
        "--answers", action="store_true", help="Also generate and score answers (slow)"
    )
    evaluation.add_argument(
        "--judge", action="store_true", help="Grade answers with an LLM (implies --answers)"
    )
    evaluation.add_argument("--top-k", type=int, default=None)
    evaluation.add_argument("--out", help="Save the run as JSON to compare later")
    evaluation.add_argument(
        "--verbose", action="store_true", help="Show what was retrieved on a miss"
    )
    evaluation.set_defaults(func=cmd_eval)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(CONFIG, args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # str(KeyError) prints only the key name, which is useless on its own.
        # Always show the exception type, and the full traceback on --debug.
        if getattr(args, "debug", False):
            import traceback

            traceback.print_exc()
        else:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
            print("Re-run with --debug for the full traceback.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
