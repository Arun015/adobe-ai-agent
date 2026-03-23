import logging
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.chain import InsightChain
from src.config import load_config
from src.llm import get_llm
from src.prompts import FAITHFULNESS_PROMPT, RELEVANCE_PROMPT
from src.reranker import Reranker
from src.retriever import HybridRetriever

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
INDEX_PATH = _ROOT / "faiss_index"
TEST_CASES_PATH = _HERE / "test_cases.yaml"


def load_test_cases() -> list[dict]:
    with open(TEST_CASES_PATH, "r") as f:
        return yaml.safe_load(f)


def score_faithfulness(llm, answer: str, context: str) -> str:
    truncated = context[:5000] if context else "(no context)"
    prompt = FAITHFULNESS_PROMPT.format(context=truncated, answer=answer)
    response = llm.invoke([HumanMessage(content=prompt)])
    return "YES" if response.content.strip().upper().startswith("YES") else "NO"


def score_relevance(llm, question: str, answer: str, ground_truth: str) -> str:
    prompt = RELEVANCE_PROMPT.format(question=question, ground_truth=ground_truth, answer=answer)
    response = llm.invoke([HumanMessage(content=prompt)])
    return "YES" if response.content.strip().upper().startswith("YES") else "NO"


def print_results_table(results: list[dict]) -> None:
    header = f"{'Question':<52} {'Faithful':>8} {'Relevant':>8} {'Confidence':>10}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for r in results:
        q = r["question"][:50]
        print(f"{q:<52} {r['faithfulness']:>8} {r['relevance']:>8} {r['confidence']:>10}")
    print("=" * len(header))


def print_summary(results: list[dict]) -> None:
    total = len(results)
    faithful = sum(1 for r in results if r["faithfulness"] == "YES")
    relevant = sum(1 for r in results if r["relevance"] == "YES")
    print(f"\nFaithfulness: {faithful}/{total}")
    print(f"Relevance:    {relevant}/{total}")


def main() -> None:
    if not (INDEX_PATH / "index.faiss").exists():
        logger.warning("FAISS index not found. Run python ingest.py first.")
        sys.exit(1)

    config = load_config()
    test_cases = load_test_cases()
    llm = get_llm(config)
    retriever = HybridRetriever(config)
    reranker = Reranker(config)
    chain = InsightChain(llm=llm, retriever=retriever, reranker=reranker, config=config)

    results = []
    for i, case in enumerate(test_cases, 1):
        question = case["question"]
        logger.info("Evaluating %d/%d: %s", i, len(test_cases), question[:60])
        output = chain.run(question)
        faithfulness = score_faithfulness(llm, output["answer"], output.get("context", ""))
        relevance = score_relevance(llm, question, output["answer"], case["ground_truth"])
        results.append({
            "question": question,
            "ground_truth": case["ground_truth"],
            "answer": output["answer"],
            "faithfulness": faithfulness,
            "relevance": relevance,
            "confidence": output["confidence"],
        })

    print_results_table(results)
    print_summary(results)


if __name__ == "__main__":
    main()
