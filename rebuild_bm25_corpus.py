from pathlib import Path

from app.core.config import get_settings
from app.services.ingestion import (
    load_file,
    chunk_documents,
    SUPPORTED
)
from app.rag.vectorstore import save_bm25_corpus

settings = get_settings()

folders = [
    Path(settings.sample_kb_dir),
    Path(settings.upload_dir)
]

all_docs = []

for folder in folders:
    if not folder.exists():
        continue

    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            all_docs.extend(load_file(path))

chunks = chunk_documents(all_docs)

save_bm25_corpus(chunks)

print(f"Documents: {len(all_docs)}")
print(f"Chunks: {len(chunks)}")
print("BM25 corpus successfully created.")