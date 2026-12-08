#!/usr/bin/env python
"""Inspect chunks for the neural networks query."""
from rag.config import get_settings
from rag.embeddings import embed_texts
from rag.vector_store import get_vector_store

settings = get_settings()
store = get_vector_store(settings)

query = "What are the main types of neural networks?"
query_embedding = embed_texts([query], settings)[0]

# Get top 20 raw chunks
raw_results = store.query(query_embedding, n_results=20)

print("Top 20 chunks by similarity (no filtering):")
print("="*80)

for i, result in enumerate(raw_results, 1):
    source = result.metadata.get("source", "?")
    page = result.metadata.get("page", "?")
    distance = result.distance
    similarity = 1 - distance

    print(f"\n[{i:2}] Similarity: {similarity:.4f} | {source} page {page}")
    print(f"     Chunk ID: {result.chunk_id}")
    print(f"     Text: {result.text[:200]}")
    if len(result.text) > 200:
        print(f"           ... (total {len(result.text)} chars)")
