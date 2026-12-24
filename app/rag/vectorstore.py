import time
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from app.core.config import get_settings
import json
from pathlib import Path

settings = get_settings()

_embeddings = None
_vectorstore = None
EMBEDDING_DIMENSIONS = 384


def get_embedding_dimension() -> int:
    return EMBEDDING_DIMENSIONS


def get_embeddings():
    global _embeddings

    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    return _embeddings


def ensure_index():
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")

    desired_dimension = get_embedding_dimension()

    pc = Pinecone(api_key=settings.pinecone_api_key)

    names = [x["name"] for x in pc.list_indexes()]

    if settings.pinecone_index_name in names:
        index_info = pc.describe_index(settings.pinecone_index_name)
        current_dimension = getattr(index_info, "dimension", None)

        if current_dimension is not None and current_dimension != desired_dimension:
            raise ValueError(
                f"Existing Pinecone index dimension is {current_dimension}, "
                f"but MiniLM requires {desired_dimension}. "
                "Create a new index with dimension 384."
            )

    else:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            ),
        )

        while not pc.describe_index(settings.pinecone_index_name).status["ready"]:
            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)


def get_vectorstore():
    global _vectorstore

    if _vectorstore is None:
        index = ensure_index()

        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=get_embeddings(),
            namespace=settings.pinecone_namespace,
        )

    return _vectorstore


# def get_retriever():
#     return get_vectorstore().as_retriever(
#         search_kwargs={"k": settings.top_k}
#     )

# def add_documents(chunks):
#     store = get_vectorstore()
#     return store.add_documents(chunks)

# hybrid retrive
def save_bm25_corpus(chunks):
    """
    Persist document chunks locally for BM25 retrieval.
    """

    path = Path(settings.bm25_corpus_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing = []

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    existing_keys = {
        (item["page_content"], item["metadata"].get("source"))
        for item in existing
    }

    for doc in chunks:
        key = (
            doc.page_content,
            doc.metadata.get("source")
        )

        if key not in existing_keys:
            existing.append({
                "page_content": doc.page_content,
                "metadata": doc.metadata
            })
            existing_keys.add(key)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)

    from app.rag.hybrid_retriever import invalidate_bm25_cache
    invalidate_bm25_cache()


def add_documents(chunks):
    store = get_vectorstore()

    ids = store.add_documents(chunks)

    save_bm25_corpus(chunks)

    return ids

