import logging

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, config: dict) -> None:
        model_name = config["reranker"]["model_name"]
        self._top_n = config["reranker"]["top_n"]
        self._model = CrossEncoder(model_name)
        logger.info("Reranker loaded model: %s", model_name)

    def rerank(self, query: str, docs: list[Document]) -> list[Document]:
        if not docs:
            return []
        pairs = [[query, doc.page_content] for doc in docs]
        scores = self._model.predict(pairs)
        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        top = [doc for _, doc in ranked[: self._top_n]]
        logger.info("Reranked to top %d docs", len(top))
        return top
