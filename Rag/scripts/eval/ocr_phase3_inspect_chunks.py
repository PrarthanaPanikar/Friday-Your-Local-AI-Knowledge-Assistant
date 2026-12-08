#!/usr/bin/env python
"""Inspect chunks to see if OCR metadata exists."""
import chromadb
from pathlib import Path

VECTOR_STORE_DIR = Path(__file__).parent / "vector_store"
COLLECTION_NAME = "rag_documents"

# Connect to production vector store
client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
collection = client.get_collection(name=COLLECTION_NAME)

# Get first 20 chunks with metadata and content
results = collection.get(limit=20, include=["metadatas", "documents"])

print("Sample chunks from production index:\n")
for i, (chunk_id, metadata, content) in enumerate(zip(results["ids"], results["metadatas"], results["documents"])):
    print(f"\n{i+1}. {chunk_id}")
    print(f"   Source: {metadata.get('source', 'N/A')}")
    print(f"   Page: {metadata.get('page', 'N/A')}")
    print(f"   OCR Source: {metadata.get('ocr_source', 'N/A')}")
    print(f"   OCR Confidence: {metadata.get('ocr_confidence', 'N/A')}")
    print(f"   Content (first 100 chars): {content[:100]}")
