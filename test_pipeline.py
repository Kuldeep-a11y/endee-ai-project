"""
Unit tests for the Smart Document Q&A pipeline.
Run:  pytest tests/test_pipeline.py -v
"""

import sys
import os
import json
import tempfile
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_pipeline import (
    chunk_text,
    load_documents,
    build_context,
    _answer_heuristic,
    Embedder,
)


# ──────────────────────────────────────────────
# chunk_text
# ──────────────────────────────────────────────

class TestChunkText:
    def test_empty_string(self):
        assert chunk_text("") == []

    def test_short_text_single_chunk(self):
        text = "Hello world"
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        assert chunks == ["Hello world"]

    def test_splits_into_multiple_chunks(self):
        text = "A" * 1000
        chunks = chunk_text(text, chunk_size=200, overlap=50)
        assert len(chunks) > 1

    def test_overlap_means_content_repeated(self):
        text = "word " * 100          # 500 chars
        chunks = chunk_text(text, chunk_size=50, overlap=20)
        # each consecutive pair should share some content
        for a, b in zip(chunks, chunks[1:]):
            shared = set(a.split()) & set(b.split())
            assert len(shared) > 0

    def test_no_empty_chunks(self):
        text = "\n".join(["sentence " * 10] * 20)
        chunks = chunk_text(text, chunk_size=50, overlap=10)
        assert all(c.strip() for c in chunks)


# ──────────────────────────────────────────────
# load_documents
# ──────────────────────────────────────────────

class TestLoadDocuments:
    def test_loads_txt_files(self, tmp_path):
        (tmp_path / "a.txt").write_text("hello world", encoding="utf-8")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 1
        assert docs[0]["content"] == "hello world"
        assert docs[0]["filename"] == "a.txt"

    def test_loads_md_files(self, tmp_path):
        (tmp_path / "b.md").write_text("# Title\nContent here.", encoding="utf-8")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 1

    def test_loads_json_files(self, tmp_path):
        data = {"content": "Some JSON content"}
        (tmp_path / "c.json").write_text(json.dumps(data), encoding="utf-8")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 1
        assert docs[0]["content"] == "Some JSON content"

    def test_ignores_unknown_extensions(self, tmp_path):
        (tmp_path / "d.pdf").write_bytes(b"%PDF-1.4")
        (tmp_path / "e.txt").write_text("keep", encoding="utf-8")
        docs = load_documents(str(tmp_path))
        fnames = [d["filename"] for d in docs]
        assert "e.txt" in fnames
        assert "d.pdf" not in fnames

    def test_empty_directory(self, tmp_path):
        docs = load_documents(str(tmp_path))
        assert docs == []


# ──────────────────────────────────────────────
# build_context
# ──────────────────────────────────────────────

class TestBuildContext:
    def _result(self, filename, text):
        return {"meta": {"filename": filename, "text": text}}

    def test_single_result(self):
        ctx = build_context([self._result("a.txt", "hello")])
        assert "a.txt" in ctx
        assert "hello" in ctx

    def test_multiple_results_separated(self):
        results = [self._result("a.txt", "foo"), self._result("b.txt", "bar")]
        ctx = build_context(results)
        assert "---" in ctx
        assert "foo" in ctx
        assert "bar" in ctx

    def test_empty_results(self):
        ctx = build_context([])
        assert ctx == ""


# ──────────────────────────────────────────────
# _answer_heuristic
# ──────────────────────────────────────────────

class TestAnswerHeuristic:
    def test_returns_string(self):
        ans = _answer_heuristic("what is X?", "X is a thing. Y is another. Z too.")
        assert isinstance(ans, str)
        assert len(ans) > 0

    def test_fallback_on_empty_context(self):
        ans = _answer_heuristic("anything?", "")
        assert "No relevant" in ans


# ──────────────────────────────────────────────
# Embedder
# ──────────────────────────────────────────────

class TestEmbedder:
    @pytest.fixture(scope="class")
    def embedder(self):
        return Embedder()

    def test_embed_one_returns_list(self, embedder):
        vec = embedder.embed_one("hello world")
        assert isinstance(vec, list)
        assert len(vec) == 384

    def test_embed_batch(self, embedder):
        vecs = embedder.embed(["foo", "bar", "baz"])
        assert vecs.shape == (3, 384)

    def test_normalised_vectors(self, embedder):
        import numpy as np
        vec = embedder.embed_one("normalisation test")
        norm = np.linalg.norm(vec)
        assert abs(norm - 1.0) < 1e-5

    def test_similar_texts_are_closer(self, embedder):
        import numpy as np
        vecs = embedder.embed([
            "vector database for AI",
            "vector store for machine learning",
            "recipe for chocolate cake",
        ])
        sim_related = float(np.dot(vecs[0], vecs[1]))
        sim_unrelated = float(np.dot(vecs[0], vecs[2]))
        assert sim_related > sim_unrelated