#!/usr/bin/env python
"""Test what Friday actually sees for the failing query."""
from rag.pipeline import query_pipeline

query = "What are the main types of neural networks?"
result = query_pipeline(query)

print("="*80)
print(f"QUERY: {query}")
print("="*80)
print(f"\nChunks retrieved: {len(result.chunks)}")
print(f"Context length: {len(result.context)}")
print(f"\nContext sent to Friday:\n{result.context}")
print(f"\nSources: {result.sources}")
