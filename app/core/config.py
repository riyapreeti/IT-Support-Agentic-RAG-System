from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    app_name: str = "IT Support Agentic RAG"
    app_env: str = "development"
    groq_api_key: str = ""
    gemini_api_key: str = ""
    tavily_api_key: str = ""
    pinecone_api_key: str = ""
    pinecone_index_name: str = "it-support-rag"
    pinecone_namespace: str = "it-kb"
    embedding_model: str = "all-MiniLM-L6-v2"
    model: str = "openai/gpt-oss-20b"
    top_k: int = 4
    max_retries: int = 1
    admin_api_key: str = "change-merag"
    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")
    upload_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")

    # Advanced Retrieval
    dense_top_k: int = 10
    bm25_top_k: int = 10
    rerank_top_k: int = 4

    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    rrf_k: int = 60
    bm25_corpus_path: str = str(BASE_DIR / "data" / "bm25_corpus.json")

    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")




@lru_cache
def get_settings() -> Settings:
    return Settings()