import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from src.prompts import REWRITE_PROMPT

logger = logging.getLogger(__name__)


class QueryRewriter:
    def __init__(self, llm: BaseChatModel, corpus_years: list[str]) -> None:
        self._llm = llm
        min_year = corpus_years[0] if corpus_years else "2021"
        max_year = corpus_years[-1] if corpus_years else "2024"
        across_years = " ".join(f"Fiscal Year {y}" for y in corpus_years)
        self._prompt_template = REWRITE_PROMPT.format(
            min_year=min_year,
            max_year=max_year,
            across_years=across_years,
            query="{query}",
        )

    def rewrite(self, query: str) -> str:
        prompt = self._prompt_template.format(query=query)
        response = self._llm.invoke([HumanMessage(content=prompt)])
        rewritten = response.content.strip()
        logger.info("Rewritten query: %s", rewritten)
        return rewritten
