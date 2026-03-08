"""
pipeline/embed_and_index.py
===========================
Reads data/processed/qa_cleaned.jsonl,
embeds each Q&A pair with sentence-transformers,
builds a FAISS index, and saves:
  - data/vectorstore/faiss_index/index.faiss
  - data/vectorstore/metadata.jsonl

Run: python pipeline/embed_and_index.py
"""

import json
import os
import sys
import faiss
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

PROC        = PROJECT_ROOT / "data/processed"
VS_DIR      = PROJECT_ROOT / "data/vectorstore/faiss_index"
META_FILE   = PROJECT_ROOT / "data/vectorstore/metadata.jsonl"
INDEX_FILE  = VS_DIR / "index.faiss"
VS_DIR.mkdir(parents=True, exist_ok=True)

# Best lightweight model for semantic similarity — runs fully locally
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM   = 384
CHUNK_SIZE  = 300   # tokens approx — we chunk by word count
BATCH_SIZE  = 256


def chunk_text(text: str, max_words: int = CHUNK_SIZE) -> list:
    """Split long text into overlapping chunks of max_words."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks = []
    step = max_words - 50  # 50-word overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i: i + max_words])
        chunks.append(chunk)
        if i + max_words >= len(words):
            break
    return chunks


def load_qa_records() -> list:
    path = PROC / "qa_cleaned.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Run clean_and_filter.py first. Missing: {path}")
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line.strip()))
    print(f"Loaded {len(records):,} Q&A pairs from {path}")
    return records


def build_chunks(records: list) -> tuple:
    """
    For each Q&A pair, create chunks from the answer text.
    Returns (chunks_text_list, metadata_list).
    """
    chunks_text = []
    metadata    = []

    for rec in tqdm(records, desc="Chunking"):
        # We embed question + answer together for better retrieval
        combined = f"Q: {rec['question']}\nA: {rec['answer']}"
        for chunk in chunk_text(combined):
            chunks_text.append(chunk)
            metadata.append({
                "question":   rec["question"][:200],
                "answer":     rec["answer"][:500],
                "source":     rec["source"],
                "source_url": rec.get("source_url", ""),
                "topic_tags": rec.get("topic_tags", []),
            })

    print(f"Total chunks: {len(chunks_text):,}")
    return chunks_text, metadata


def embed_chunks(model: SentenceTransformer, chunks: list) -> np.ndarray:
    print(f"Embedding {len(chunks):,} chunks in batches of {BATCH_SIZE}...")
    embeddings = model.encode(
        chunks,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,   # cosine similarity via inner product
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    dim = embeddings.shape[1]
    # Inner product index (works as cosine sim when embeddings are normalised)
    index = faiss.IndexFlatIP(dim)
    # Wrap with IDMap so we can use sequential integer IDs
    index_with_ids = faiss.IndexIDMap(index)
    ids = np.arange(len(embeddings), dtype=np.int64)
    index_with_ids.add_with_ids(embeddings, ids)
    print(f"FAISS index built. Total vectors: {index_with_ids.ntotal:,}")
    return index_with_ids


def save_metadata(metadata: list):
    with open(META_FILE, "w", encoding="utf-8") as f:
        for i, m in enumerate(metadata):
            m["chunk_id"] = i
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"Metadata saved → {META_FILE}")


if __name__ == "__main__":
    print("=" * 60)
    print("RHYTHM — Embed & Index Pipeline")
    print("=" * 60)

    print(f"\nLoading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    records = load_qa_records()
    chunks_text, metadata = build_chunks(records)

    embeddings = embed_chunks(model, chunks_text)

    index = build_faiss_index(embeddings)

    faiss.write_index(index, str(INDEX_FILE))
    print(f"FAISS index saved → {INDEX_FILE}")

    save_metadata(metadata)

    print("\n✅ Embed & index step complete.")
    print("   Your RAG system is ready.")
    print(f"   Index vectors: {index.ntotal:,}")
    print(f"   Index file:    {INDEX_FILE}")
