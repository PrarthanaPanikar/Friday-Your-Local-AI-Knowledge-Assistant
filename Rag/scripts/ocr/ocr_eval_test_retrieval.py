"""
OCR Evaluation Retrieval Test

Tests retrieval from the temporary OCR-enabled collection using
distinctive phrases from actual OCR-extracted text.
"""

import sys
import os
from pathlib import Path

# Configure for OCR evaluation collection
os.environ["RAG_COLLECTION"] = "rag_documents_ocr_eval"
os.environ["RAG_VECTOR_STORE_DIR"] = str(Path(__file__).parent / "vector_store_ocr_eval")
os.environ["RAG_CHUNK_SIZE"] = "300"
os.environ["RAG_CHUNK_OVERLAP"] = "50"

from rag.retrieval import retrieve
from rag.config import get_settings
from rag.vector_store import get_vector_store

print("=" * 70)
print("OCR Evaluation Retrieval Test")
print("=" * 70)
print()

settings = get_settings()
store = get_vector_store(settings)
collection_info = store.get_collection_info()

print(f"Collection: {collection_info['name']}")
print(f"Vector Store: {collection_info['vector_store_dir']}")
print(f"Chunks: {collection_info['count']}")
print()

if collection_info['count'] == 0:
    print("ERROR: Evaluation collection is empty")
    print("Please run ocr_eval_ingest.py first")
    sys.exit(1)

# Test queries - these would be distinctive phrases from OCR text
# For now, we'll use generic test queries
test_queries = [
    "artificial intelligence",
    "machine learning",
    "data",
    "algorithm",
    "neural network",
]

print("=" * 70)
print("Retrieval Tests")
print("=" * 70)
print()

all_results = []

for query in test_queries:
    print(f"\nQuery: '{query}'")
    print("-" * 50)

    try:
        chunks = retrieve(
            query=query,
            settings=settings,
            store=store,
            top_k=4,
            threshold=0.7,
        )

        if not chunks:
            print("  Result: No chunks retrieved")
            continue

        print(f"  Retrieved: {len(chunks)} chunk(s)")

        for i, chunk in enumerate(chunks, 1):
            page_info = f" (page {chunk.page})" if chunk.page else ""
            print(f"\n  [{i}] {chunk.file_name}{page_info}")
            print(f"      Rank: {i}")
            print(f"      Distance: {chunk.distance:.6f}")
            print(f"      Similarity: {chunk.similarity:.6f}")
            print(f"      OCR metadata: {'ocr' in chunk.metadata}")
            if 'ocr' in chunk.metadata:
                print(f"      OCR=true: {chunk.metadata.get('ocr') == True}")
                if 'ocr_confidence' in chunk.metadata:
                    print(f"      OCR Confidence: {chunk.metadata['ocr_confidence']}")
            print(f"      Chunk ID: {chunk.chunk_id}")
            print(f"      Text: {chunk.text[:100]}...")

            all_results.append({
                "query": query,
                "file_name": chunk.file_name,
                "page": chunk.page,
                "distance": chunk.distance,
                "similarity": chunk.similarity,
                "ocr": chunk.metadata.get('ocr', False),
            })

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()

# Summary
print()
print("=" * 70)
print("Retrieval Summary")
print("=" * 70)

if all_results:
    ocr_retrieved = sum(1 for r in all_results if r['ocr'])
    print(f"\nTotal chunks retrieved: {len(all_results)}")
    print(f"Chunks with OCR=true: {ocr_retrieved}")
    print(f"Chunks without OCR: {len(all_results) - ocr_retrieved}")

    if ocr_retrieved > 0:
        print("\nâœ… OCR retrieval working: Successfully retrieved OCR-extracted chunks")
    else:
        print("\nâš ï¸  No OCR chunks retrieved")
        print("   Native text retrieval is working, but OCR text not in top results")
else:
    print("No retrieval results")

print("=" * 70)
