import logging
import pickle
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import pdfplumber
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from src.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def extract_year(filename: str) -> str:
    match = re.search(r"fy(\d{4})", filename.lower())
    if match:
        return match.group(1)
    match = re.search(r"(\d{4})", filename)
    return match.group(1) if match else "unknown"


def clean_text(text: str) -> str:
    text = re.sub(r'\.{3,}', ' ', text)   
    text = re.sub(r' {3,}', ' ', text)  
    return text.strip()


def extract_page_content(page) -> str:
    return clean_text(page.extract_text() or "")


def load_pdf(pdf_path: Path) -> list[Document]:
    year = extract_year(pdf_path.name)
    documents = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            content = extract_page_content(page)
            if not content.strip():
                continue
            documents.append(Document(
                page_content=content,
                metadata={
                    "source": pdf_path.name,
                    "page": page_num,
                    "year": year,
                },
            ))
    logger.info("Loaded %d pages from %s (year=%s)", len(documents), pdf_path.name, year)
    return documents


def load_all_pdfs(data_dir: str) -> list[Document]:
    pdf_files = sorted(Path(data_dir).glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")
    all_docs = []
    for pdf_path in pdf_files:
        all_docs.extend(load_pdf(pdf_path))
    logger.info("Total pages loaded: %d", len(all_docs))
    return all_docs


def chunk_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(documents)
    logger.info("Split into %d chunks (size=%d, overlap=%d)", len(chunks), chunk_size, chunk_overlap)
    return chunks


def build_faiss_index(chunks: list[Document], embedding_model: str, index_path: str) -> None:
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(index_path)
    logger.info("FAISS index saved to %s", index_path)


def build_bm25_index(chunks: list[Document], index_path: str) -> None:
    tokenized = [chunk.page_content.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized)
    bm25_path = Path(index_path) / "bm25_docs.pkl"
    with open(bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "docs": chunks}, f)
    logger.info("BM25 index saved to %s", bm25_path)


def main() -> None:
    config = load_config()
    data_dir = "./data"
    index_path = config["vector_store"]["path"]
    chunk_size = config["chunking"]["chunk_size"]
    chunk_overlap = config["chunking"]["chunk_overlap"]
    embedding_model = config["embeddings"]["model_name"]

    Path(index_path).mkdir(parents=True, exist_ok=True)

    documents = load_all_pdfs(data_dir)
    chunks = chunk_documents(documents, chunk_size, chunk_overlap)

    if not chunks:
        logger.error("No chunks produced — check PDFs in %s", data_dir)
        sys.exit(1)

    build_faiss_index(chunks, embedding_model, index_path)
    build_bm25_index(chunks, index_path)
    logger.info("Ingestion complete")


if __name__ == "__main__":
    main()
