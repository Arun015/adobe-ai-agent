import logging
import pickle
import re
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

_YEAR_PATTERNS = [
    re.compile(r"\bfy\s*(\d{4})\b", re.IGNORECASE),
    re.compile(r"\bfiscal\s+(?:year\s+)?(\d{4})\b", re.IGNORECASE),
    re.compile(r"\b(\d{4})\s+annual\s+report\b", re.IGNORECASE),
    re.compile(r"\bend\s+of\s+fiscal\s+(\d{4})\b", re.IGNORECASE),
]


def extract_year(query: str) -> str | None:
    for pattern in _YEAR_PATTERNS:
        m = pattern.search(query)
        if m:
            return m.group(1)
    return None


class HybridRetriever:
    def __init__(self, config: dict) -> None:
        self._dense_top_k = config["retrieval"]["dense_top_k"]
        self._sparse_top_k = config["retrieval"]["sparse_top_k"]
        index_path = config["vector_store"]["path"]
        embedding_model = config["embeddings"]["model_name"]

        embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self._faiss = FAISS.load_local(
            index_path, embeddings, allow_dangerous_deserialization=True
        )

        bm25_path = Path(index_path) / "bm25_docs.pkl"
        with open(bm25_path, "rb") as f:
            data = pickle.load(f)
        self._bm25 = data["bm25"]
        self._bm25_docs = data["docs"]

        logger.info("HybridRetriever loaded FAISS and BM25 indexes")

    @property
    def corpus_years(self) -> list[str]:
        years = sorted({
            d.metadata.get("year")
            for d in self._bm25_docs
            if d.metadata.get("year")
        })
        return years

    def retrieve(self, query: str, year: str | None = None) -> list[Document]:
        dense_results = self._dense_search(query, year)
        sparse_results = self._sparse_search(query, year)
        merged = self._rrf(dense_results, sparse_results)
        logger.info(
            "Retrieved %d docs for query (year filter: %s)",
            len(merged),
            year or "none",
        )
        return merged

    def _dense_search(self, query: str, year: str | None) -> list[Document]:
        if year:
            return self._faiss.similarity_search(
                query, k=self._dense_top_k, filter={"year": year}
            )
        return self._faiss.similarity_search(query, k=self._dense_top_k)

    def _sparse_search(self, query: str, year: str | None) -> list[Document]:
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        if year:
            pool = [self._bm25_docs[i] for i in top_indices[: self._sparse_top_k * 8]]
            return [d for d in pool if d.metadata.get("year") == year][: self._sparse_top_k]
        return [self._bm25_docs[i] for i in top_indices[: self._sparse_top_k]]

    def _rrf(self, dense: list[Document], sparse: list[Document]) -> list[Document]:
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for rank, doc in enumerate(dense):
            key = doc.page_content[:200]
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank + 60)
            doc_map[key] = doc

        for rank, doc in enumerate(sparse):
            key = doc.page_content[:200]
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank + 60)
            doc_map[key] = doc

        ranked_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
        return [doc_map[k] for k in ranked_keys]
