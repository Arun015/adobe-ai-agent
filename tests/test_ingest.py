import os
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

INDEX_PATH = "./faiss_index"


def test_chunking_produces_non_empty_chunks() -> None:
    words = " ".join(["word"] * 500)
    doc = Document(page_content=words)
    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
    chunks = splitter.split_documents([doc])
    assert len(chunks) > 0
    assert all(len(c.page_content.strip()) > 0 for c in chunks)


def test_faiss_index_files_exist() -> None:
    if not Path(f"{INDEX_PATH}/index.faiss").exists():
        pytest.skip("FAISS index not built yet — run python ingest.py first")
    assert Path(f"{INDEX_PATH}/index.pkl").exists()
    assert Path(f"{INDEX_PATH}/bm25_docs.pkl").exists()
