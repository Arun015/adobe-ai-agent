from pathlib import Path

import pytest
import yaml
from langchain_core.documents import Document

INDEX_PATH = "./faiss_index"


def _config() -> dict:
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def retriever():
    if not Path(f"{INDEX_PATH}/index.faiss").exists():
        pytest.skip("FAISS index not built yet — run python ingest.py first")
    from src.retriever import HybridRetriever
    return HybridRetriever(_config())


@pytest.fixture(scope="module")
def reranker():
    if not Path(f"{INDEX_PATH}/index.faiss").exists():
        pytest.skip("FAISS index not built yet — run python ingest.py first")
    from src.reranker import Reranker
    return Reranker(_config())


def test_retrieve_returns_results(retriever) -> None:
    results = retriever.retrieve("revenue performance")
    assert len(results) > 0


def test_reranker_returns_top_n(retriever, reranker) -> None:
    docs = retriever.retrieve("quarterly earnings")
    reranked = reranker.rerank("quarterly earnings", docs)
    assert len(reranked) <= _config()["reranker"]["top_n"]


def test_rrf_deduplicates(retriever) -> None:
    doc_a = Document(page_content="Adobe revenue grew in FY2023 significantly.")
    doc_b = Document(page_content="Adobe revenue grew in FY2023 significantly.")
    doc_c = Document(page_content="Digital Media segment drove growth.")
    merged = retriever._rrf([doc_a, doc_c], [doc_b, doc_c])
    contents = [d.page_content[:200] for d in merged]
    assert len(contents) == len(set(contents))
