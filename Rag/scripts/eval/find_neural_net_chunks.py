#!/usr/bin/env python
"""Find all chunks mentioning neural networks in the index."""
from rag.vector_store import get_vector_store
from rag.config import get_settings

settings = get_settings()
store = get_vector_store(settings)

# Get ALL chunks (this will get a subset; ChromaDB limits)
all_chunks = store._collection.get(include=["documents", "metadatas"])

print(f"Total chunks in collection: {len(all_chunks['ids'])}")
print("\nChunks mentioning 'neural network' or 'CNN' or 'RNN':")
print("="*80)

count = 0
for chunk_id, metadata, text in zip(all_chunks["ids"], all_chunks["metadatas"], all_chunks["documents"]):
    if any(term in text.lower() for term in ["neural network", "cnn", "rnn", "convol", "recur"]):
        source = metadata.get("source", "?")
        page = metadata.get("page", "?")
        ocr = metadata.get("ocr", False)
        count += 1
        print(f"\n[{count}] {source} page {page} (OCR: {ocr})")
        print(f"    ID: {chunk_id}")
        print(f"    Text: {text[:150]}")
        if count >= 15:
            break

print(f"\n... (found at least {count} relevant chunks)")
