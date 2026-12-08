#!/usr/bin/env python
"""Retrieval Quality Diagnosis - 4 test queries"""
from rag.config import get_settings
from rag.embeddings import embed_texts
from rag.vector_store import get_vector_store
from rag.retrieval import retrieve, build_context

settings = get_settings()
store = get_vector_store(settings)
DEFAULT_THRESHOLD = 0.7

queries = [
    "What are the main types of neural networks?",
    "Explain supervised learning.",
    "Explain transformer attention.",
    "What is a loss function?"
]

print("="*80)
print("RETRIEVAL QUALITY DIAGNOSIS")
print("="*80)

for query in queries:
    print(f"\nQUERY: {query}")
    print("-" * 80)

    query_embedding = embed_texts([query], settings)[0]
    raw_results = store.query(query_embedding, n_results=10)

    print(f"\nTop 10 raw results (threshold={DEFAULT_THRESHOLD}):")
    for i, result in enumerate(raw_results, 1):
        source = result.metadata.get("source", "?")
        page = result.metadata.get("page", "N/A")
        distance = result.distance
        similarity = 1 - distance
        status = "PASS" if distance < DEFAULT_THRESHOLD else "FILTER"
        print(f"  [{i:2}] {status:6} | Sim: {similarity:.4f} | {source} p{page}")
        print(f"       {result.text[:80]}")

    retrieved = retrieve(query, top_k=4, threshold=DEFAULT_THRESHOLD, settings=settings)
    print(f"\nAfter threshold filter (top 4): {len(retrieved)} chunks")

    if retrieved:
        for i, chunk in enumerate(retrieved, 1):
            print(f"  [{i}] {chunk.source}")
            if chunk.page:
                print(f"      Page {chunk.page} | Sim {chunk.similarity:.4f}")
    else:
        print("  NO CHUNKS RETRIEVED")

print("\n" + "="*80)
print("Settings Summary:")
print(f"  Threshold: {DEFAULT_THRESHOLD}")
print(f"  Embedding model: {settings.embedding_model_name}")
print(f"  Collection: {settings.collection_name}")
print(f"  Total chunks: {store.get_collection_info()['count']}")
