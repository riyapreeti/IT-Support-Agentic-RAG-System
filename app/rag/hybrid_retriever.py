
import json
import logging
import re

from pathlib import Path
from functools import lru_cache

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder

from app.core.config import get_settings
from app.rag.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)

settings = get_settings()

_bm25_retriever = None
_reranker = None


def tokenize(text: str):
    return re.findall(r"\b\w+\b", text.lower())


def load_bm25_retriever():
    global _bm25_retriever

    if _bm25_retriever is not None:
        return _bm25_retriever

    path = Path(settings.bm25_corpus_path)

    if not path.exists():
        raise RuntimeError(
            "BM25 corpus not found. Re-ingest your knowledge base."
        )

    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not records:
        raise RuntimeError("BM25 corpus is empty.")

    documents = [
        Document(
            page_content=item["page_content"],
            metadata=item["metadata"]
        )
        for item in records
    ]

    retriever = BM25Retriever.from_documents(
        documents,
        preprocess_func=tokenize
    )

    retriever.k = settings.bm25_top_k

    _bm25_retriever = retriever

    logger.info("BM25 initialized with %s documents", len(documents))

    return _bm25_retriever


def get_reranker():
    global _reranker

    if _reranker is None:
        _reranker = CrossEncoder(
            settings.reranker_model,
            device="cpu"
        )

    return _reranker


def reciprocal_rank_fusion(dense_docs, bm25_docs):
    """
    Combine dense and sparse retrieval rankings using RRF.
    """

    scores = {}
    documents = {}

    for rank, doc in enumerate(dense_docs, start=1):
        key = doc.page_content

        scores[key] = scores.get(key, 0) + (
            1 / (settings.rrf_k + rank)
        )

        documents[key] = doc

    for rank, doc in enumerate(bm25_docs, start=1):
        key = doc.page_content

        scores[key] = scores.get(key, 0) + (
            1 / (settings.rrf_k + rank)
        )

        documents[key] = doc

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return [documents[key] for key, _ in ranked]


def rerank_documents(query, documents):
    """
    Rerank retrieved documents using query-document relevance.
    """

    if not documents:
        return []

    reranker = get_reranker()

    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        doc for doc, score in ranked[:settings.rerank_top_k]
    ]


def hybrid_retrieve(query: str):
    """
    Dense Search + BM25 + RRF + Cross-Encoder Reranking.
    """

    # 1. Dense vector retrieval
    dense_docs = get_vectorstore().similarity_search(
        query,
        k=settings.dense_top_k
    )

    # 2. Sparse keyword retrieval
    bm25_docs = load_bm25_retriever().invoke(query)

    # 3. Reciprocal Rank Fusion
    fused_docs = reciprocal_rank_fusion(
        dense_docs,
        bm25_docs
    )

    # 4. Cross-Encoder reranking
    final_docs = rerank_documents(
        query,
        fused_docs
    )

    logger.info(
        "Retrieval: dense=%d, bm25=%d, fused=%d, final=%d",
        len(dense_docs),
        len(bm25_docs),
        len(fused_docs),
        len(final_docs)
    )

    return final_docs

def invalidate_bm25_cache():
    global _bm25_retriever
    _bm25_retriever = None
