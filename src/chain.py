import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from src.confidence import ConfidenceGate
from src.prompts import (
    ANSWER_PROMPT,
    COMPOUND_ANSWER_PROMPT,
    DECOMPOSITION_PROMPT,
    NEEDS_DECOMPOSITION_PROMPT,
    NO_INFO_RESPONSE,
)
from src.reranker import Reranker
from src.retriever import HybridRetriever, extract_year
from src.rewriter import QueryRewriter

logger = logging.getLogger(__name__)

_TREND_KEYWORDS = frozenset({
    "trend", "growth", "change", "year over year",
    "over time", "across fiscal", "compare",
})


def _is_trend_query(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in _TREND_KEYWORDS)


class InsightChain:
    def __init__(
        self,
        llm: BaseChatModel,
        retriever: HybridRetriever,
        reranker: Reranker,
        config: dict,
    ) -> None:
        self._llm = llm
        self._retriever = retriever
        self._reranker = reranker
        self._rewriter = QueryRewriter(llm, retriever.corpus_years)
        self._confidence = ConfidenceGate(llm)
        self._decomposed_top_k: int = (
            config.get("retrieval", {}).get("decomposed_top_k", 3)
        )

    def run(self, query: str) -> dict:
        rewritten = self._rewriter.rewrite(query)
        is_compound = self._needs_decomposition(rewritten) or _is_trend_query(rewritten)

        if is_compound:
            sub_queries = self._decompose(rewritten)
            pool = self._retrieve_all(sub_queries)
            docs = self._reranker.rerank(rewritten, pool)
        else:
            year = extract_year(rewritten)
            candidates = self._retriever.retrieve(rewritten, year=year)
            docs = self._reranker.rerank(rewritten, candidates)

        context = self._assemble_context(docs)

        if not is_compound and not self._confidence.check(rewritten, context):
            return self._build_response(NO_INFO_RESPONSE, [], "low", context)

        answer = self._generate_answer(rewritten, context, is_compound)
        sources = self._extract_sources(docs)
        return self._build_response(answer, sources, "high", context)


    def _needs_decomposition(self, query: str) -> bool:
        prompt = NEEDS_DECOMPOSITION_PROMPT.format(query=query)
        response = self._llm.invoke([HumanMessage(content=prompt)])
        needs = response.content.strip().upper().startswith("YES")
        logger.info("Decomposition needed: %s", needs)
        return needs

    def _decompose(self, query: str) -> list[str]:
        prompt = DECOMPOSITION_PROMPT.format(query=query)
        response = self._llm.invoke([HumanMessage(content=prompt)])
        sub_queries = re.findall(r"^\d+\.\s*(.+)$", response.content.strip(), re.MULTILINE)
        if not sub_queries:
            logger.warning("Decomposition returned no sub-queries — using original")
            return [query]
        logger.info("Decomposed into %d sub-queries", len(sub_queries))
        for i, sq in enumerate(sub_queries, 1):
            logger.info("  Sub-query %d: %s", i, sq)
        return sub_queries

    def _retrieve_all(self, sub_queries: list[str]) -> list:
        seen: set[str] = set()
        pool: list = []
        for sq in sub_queries:
            year = extract_year(sq)
            docs = self._retriever.retrieve(sq, year=year)
            for doc in docs[: self._decomposed_top_k]:
                key = doc.page_content[:200]
                if key not in seen:
                    seen.add(key)
                    pool.append(doc)
        logger.info(
            "Pooled %d unique chunks from %d sub-queries", len(pool), len(sub_queries)
        )
        return pool

    def _assemble_context(self, docs: list) -> str:
        parts = []
        for doc in docs:
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            parts.append(f"[Source: {source}, page {page}]\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    def _generate_answer(self, query: str, context: str, is_compound: bool = False) -> str:
        template = COMPOUND_ANSWER_PROMPT if is_compound else ANSWER_PROMPT
        prompt = template.format(context=context, question=query)
        response = self._llm.invoke([HumanMessage(content=prompt)])
        return response.content.strip()

    def _extract_sources(self, docs: list) -> list[dict]:
        seen: set = set()
        sources = []
        for doc in docs:
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            key = (source, page)
            if key not in seen:
                seen.add(key)
                sources.append({"file": source, "page": page})
        return sources

    def _build_response(
        self,
        answer: str,
        sources: list,
        confidence: str,
        context: str = "",
    ) -> dict:
        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
            "context": context,
        }
