"""Offline check of incremental ingest: python test_ingest.py"""

import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np

import main
from config import Config
from store import VectorStore

embedded: list[str] = []


class FakeEmbedder:
    def __init__(self, config):
        pass

    def embed_documents(self, texts):
        embedded.extend(texts)
        return np.ones((len(texts), 4), dtype=np.float32)


def ingest(config: Config, *flags: str) -> str:
    embedded.clear()
    args = main.build_parser().parse_args(["ingest", *flags])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert args.func(config, args) == 0, out.getvalue()
    return out.getvalue()


def main_test() -> None:
    main.Embedder = FakeEmbedder
    with tempfile.TemporaryDirectory() as tmp:
        docs = Path(tmp) / "docs"
        (docs / "sub").mkdir(parents=True)
        (docs / "a.md").write_text("# A\nalpha text long enough to be a chunk")
        (docs / "b.md").write_text("# B\nbeta text long enough to be a chunk")
        (docs / "sub" / "a.md").write_text("# C\ngamma text long enough to be a chunk")
        config = Config(docs_dir=docs, index_dir=Path(tmp) / "index")

        out = ingest(config)
        assert "0 file(s) unchanged, 3 to embed, 0 removed" in out, out
        store = VectorStore.load(config.index_dir)
        # Each file keeps its own name and key: they are chunked one by one
        assert sorted(c.key for c in store.chunks) == ["a.md", "b.md", "sub/a.md"]
        assert {c.source for c in store.chunks if c.key == "b.md"} == {"b.md"}

        out = ingest(config)
        assert "3 file(s) unchanged, 0 to embed" in out and "up to date" in out, out
        assert not embedded

        (docs / "b.md").write_text("# B\nbeta changed and long enough to be kept")
        (docs / "sub" / "a.md").unlink()
        (docs / "d.txt").write_text("delta text long enough to be a chunk")
        out = ingest(config)
        assert "1 file(s) unchanged, 2 to embed, 1 removed" in out, out
        assert not any("alpha" in t for t in embedded), embedded
        store = VectorStore.load(config.index_dir)
        assert sorted(c.key for c in store.chunks) == ["a.md", "b.md", "d.txt"]
        assert [c.id for c in store.chunks] == list(range(len(store.chunks)))
        assert store.vectors.shape == (len(store.chunks), 4)
        assert any("beta changed and long enough to be kept" in c.text for c in store.chunks)

        out = ingest(config, "--rebuild")
        assert "3 to embed" in out, out

        config.chunk_size = 900
        out = ingest(config)
        assert "settings changed (chunk_size)" in out and "3 to embed" in out, out
    print("ok")


if __name__ == "__main__":
    main_test()
