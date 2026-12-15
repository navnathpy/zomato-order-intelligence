"""Part D Task 2 — Build and verify the persisted ChromaDB help-center index.

Run from repository root:
  PowerShell: $env:PYTHONPATH="."; python scripts/partD_build_index.py
  Bash/macOS: PYTHONPATH=. python scripts/partD_build_index.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
CHROMA_DIR = Path("chroma_store")
COLLECTION_NAME = "zomato_help_center"
HELP_CENTER_PATH = Path("data/help_center.json")


def build_index() -> dict[str, Any]:
    docs = json.loads(HELP_CENTER_PATH.read_text(encoding="utf-8"))
    raw_texts = [d["text"] for d in docs]
    indexed_texts = [f"{d['doc_id']}: {d['text']}" for d in docs]
    doc_ids = [d["doc_id"] for d in docs]
    categories = [d["doc_id"].split("-")[1] for d in docs]

    # Measure maximum character lengths (text alone vs. indexed string)
    max_raw_len = max(len(t) for t in raw_texts)
    max_indexed_len = max(len(t) for t in indexed_texts)

    # Verify RecursiveCharacterTextSplitter(chunk_size=300) keeps 1 doc == 1 chunk
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    raw_chunk_counts = [len(splitter.split_text(t)) for t in raw_texts]
    idx_chunk_counts = [len(splitter.split_text(t)) for t in indexed_texts]
    assert all(c == 1 for c in raw_chunk_counts), f"Unexpected chunk splits (raw): {raw_chunk_counts}"
    assert all(c == 1 for c in idx_chunk_counts), f"Unexpected chunk splits (indexed): {idx_chunk_counts}"

    # Embed with normalised embeddings (same model for docs and queries)
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = embedder.encode(indexed_texts, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    expected_dim = embedder.get_sentence_embedding_dimension()
    assert embeddings.shape == (len(docs), expected_dim), (
        f"Unexpected embedding shape: {embeddings.shape}"
    )
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), f"Non-unit embedding norms: min={norms.min()}, max={norms.max()}"

    # Rebuild persisted ChromaDB collection with cosine space cleanly
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=doc_ids,
        documents=indexed_texts,
        embeddings=embeddings.tolist(),
        metadatas=[{"category": cat, "doc_id": did} for did, cat in zip(doc_ids, categories)],
    )
    count = collection.count()
    assert count == len(docs), f"Expected {len(docs)} documents in Chroma, found {count}"

    # Demonstrate one metadata-filtered query (refund policies: category == 'RF')
    demo_query = "How long does it take to get my money back after cancelling an order?"
    q_emb = embedder.encode([demo_query], normalize_embeddings=True).tolist()
    filtered_res = collection.query(
        query_embeddings=q_emb,
        n_results=3,
        where={"category": "RF"},
        include=["documents", "distances", "metadatas"],
    )

    filtered_hits = []
    for doc_id, doc_text, dist, meta in zip(
        filtered_res["ids"][0],
        filtered_res["documents"][0],
        filtered_res["distances"][0],
        filtered_res["metadatas"][0],
    ):
        filtered_hits.append({
            "doc_id": doc_id,
            "category": meta["category"],
            "distance": round(float(dist), 4),
            "cosine_similarity": round(float(1.0 - dist), 4),
            "text": doc_text,
        })

    return {
        "embed_model": EMBED_MODEL_NAME,
        "embedding_dim": int(expected_dim),
        "max_norm_err": float(np.max(np.abs(norms - 1.0))),
        "max_raw_len": int(max_raw_len),
        "max_indexed_len": int(max_indexed_len),
        "collection_count": int(count),
        "demo_query": demo_query,
        "filtered_hits": filtered_hits,
    }


def main() -> None:
    info = build_index()
    print(f"Embedding model: {info['embed_model']} | dim={info['embedding_dim']} | max unit-norm err={info['max_norm_err']:.2e}")
    print(f"Longest policy text: {info['max_raw_len']} chars | Longest '<doc_id>: <text>': {info['max_indexed_len']} chars")
    print("RecursiveCharacterTextSplitter(chunk_size=300): all 18 docs remain 1 chunk (both raw & indexed)")
    print(f"ChromaDB persisted collection '{COLLECTION_NAME}' count: {info['collection_count']} (space=cosine)")
    print(f"\nMetadata-filtered query (where category='RF'): \"{info['demo_query']}\"")
    for rank, hit in enumerate(info["filtered_hits"], start=1):
        print(f"  {rank}. {hit['doc_id']} (cat={hit['category']}, sim={hit['cosine_similarity']:.4f}) -> {hit['text']}")


if __name__ == "__main__":
    main()