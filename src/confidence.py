import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from src.prompts import CONFIDENCE_PROMPT

logger = logging.getLogger(__name__)


class ConfidenceGate:
    def __init__(self, llm: BaseChatModel) -> None:
        self._llm = llm

    def check(self, query: str, context: str) -> bool:
        prompt = CONFIDENCE_PROMPT.format(query=query, context=context[:3000])
        response = self._llm.invoke([HumanMessage(content=prompt)])
        result = response.content.strip().upper()
        is_sufficient = result.startswith("YES")
        logger.info("Confidence gate: %s (raw: %s)", "sufficient" if is_sufficient else "insufficient", result[:40])
        return is_sufficient
