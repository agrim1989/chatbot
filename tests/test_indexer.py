import os

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

import indexer


@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=32)


def test_list_documents_keeps_supported_files(tmp_path):
    for name in ("b.txt", "a.PDF", "notes.docx"):
        (tmp_path / name).write_text("x")
    assert [p.name for p in indexer.list_documents(tmp_path)] == ["a.PDF", "b.txt"]
    assert indexer.list_documents(tmp_path / "missing") == []


def test_index_is_built_and_searchable(tmp_path, embeddings):
    path = tmp_path / "facts.txt"
    path.write_text("FAISS stores vectors.")
    store = indexer.get_index(path, embeddings, tmp_path / "index")
    assert store.similarity_search("FAISS stores vectors.", k=1)[0].page_content == "FAISS stores vectors."


def test_index_is_reused_until_the_document_changes(tmp_path, embeddings, monkeypatch):
    path = tmp_path / "facts.txt"
    path.write_text("old text")
    indexer.get_index(path, embeddings, tmp_path / "index")

    real_split = indexer.load_and_split
    calls = []
    monkeypatch.setattr(indexer, "load_and_split", lambda p: calls.append(p) or real_split(p))
    indexer.get_index(path, embeddings, tmp_path / "index")
    assert calls == []

    path.write_text("new text")
    later = path.stat().st_mtime + 60
    os.utime(path, (later, later))
    store = indexer.get_index(path, embeddings, tmp_path / "index")
    assert calls == [path]
    assert store.similarity_search("new text", k=1)[0].page_content == "new text"


def test_empty_document_is_rejected(tmp_path, embeddings):
    path = tmp_path / "empty.txt"
    path.write_text("")
    with pytest.raises(ValueError, match="No text found"):
        indexer.get_index(path, embeddings, tmp_path / "index")
