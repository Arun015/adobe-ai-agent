import logging
from contextlib import asynccontextmanager

from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from fastapi import FastAPI, HTTPException

from src.chain import InsightChain
from src.config import load_config
from src.llm import get_llm
from src.reranker import Reranker
from src.retriever import HybridRetriever
from src.schemas import QueryRequest, QueryResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_config: dict | None = None
_retriever: HybridRetriever | None = None
_reranker: Reranker | None = None
_chain: InsightChain | None = None


def get_chain() -> InsightChain:
    global _chain
    if _chain is None:
        llm = get_llm(_config)
        _chain = InsightChain(llm=llm, retriever=_retriever, reranker=_reranker, config=_config)
        logger.info("InsightChain initialized with LLM")
    return _chain


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config, _retriever, _reranker
    _config = load_config()
    _retriever = HybridRetriever(_config)
    _reranker = Reranker(_config)
    logger.info("Application startup complete — FAISS and reranker loaded")
    yield
    logger.info("Application shutdown")


app = FastAPI(title="Adobe AI Leadership Insight Agent", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty")
    try:
        result = get_chain().run(request.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return QueryResponse(**result)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
