#!/usr/bin/env python
"""Test more specific queries."""
from rag.pipeline import query_pipeline

queries = [
    "CNN RNN types of neural networks",
    "convolutional neural network",
    "recurrent neural network RNN",
    "types of artificial neural networks"
]

for query in queries:
    result = query_pipeline(query)
    print(f"\nQuery: {query}")
    print(f"Chunks: {len(result.chunks)}, Context: {len(result.context)} chars")
    if result.chunks:
        print(f"Top chunk: {result.chunks[0].source} (sim: {result.chunks[0].similarity:.4f})")
        print(f"Preview: {result.context[:150]}")
