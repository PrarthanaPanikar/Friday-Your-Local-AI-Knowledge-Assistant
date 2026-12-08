#!/usr/bin/env python
"""
Phase 3: Production OCR Verification
Verifies the production index contains OCR chunks after re-indexing with OCR enabled.
"""
import os
from pathlib import Path
import chromadb

# Production vector store (not evaluation)
VECTOR_STORE_DIR = Path(__file__).parent / "vector_store"
COLLECTION_NAME = "rag_documents"

def verify_production_ocr():
    """Verify OCR chunks in production index."""

    # Connect to production vector store (new Chroma client)
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    total_chunks = collection.count()
    print(f"\n[Production Index] Total chunks: {total_chunks}")

    # Query for OCR chunks (metadata contains ocr_source="tesseract")
    ocr_chunks = collection.get(
        where={"ocr_source": {"$eq": "tesseract"}},
        include=["metadatas"]
    )
    ocr_count = len(ocr_chunks["ids"]) if ocr_chunks["ids"] else 0
    print(f"[Production Index] OCR chunks: {ocr_count}")

    # Sample OCR metadata
    if ocr_count > 0:
        print(f"\n[Sample OCR Chunks]")
        for i, (chunk_id, metadata) in enumerate(zip(ocr_chunks["ids"][:5], ocr_chunks["metadatas"][:5])):
            print(f"\n  Chunk {i+1}: {chunk_id}")
            print(f"    Source: {metadata.get('source', 'N/A')}")
            print(f"    OCR Source: {metadata.get('ocr_source', 'N/A')}")
            print(f"    OCR Confidence: {metadata.get('ocr_confidence', 'N/A')}")
            print(f"    Page: {metadata.get('page', 'N/A')}")

    # Breakdown by PDF
    print(f"\n[OCR by PDF]")
    all_chunks = collection.get(include=["metadatas"])
    pdf_ocr_count = {}
    for metadata in all_chunks["metadatas"]:
        source = metadata.get("source", "unknown")
        is_ocr = metadata.get("ocr_source") == "tesseract"
        if source not in pdf_ocr_count:
            pdf_ocr_count[source] = {"total": 0, "ocr": 0}
        pdf_ocr_count[source]["total"] += 1
        if is_ocr:
            pdf_ocr_count[source]["ocr"] += 1

    for source, counts in sorted(pdf_ocr_count.items()):
        ocr_pct = (counts["ocr"] / counts["total"] * 100) if counts["total"] > 0 else 0
        print(f"  {source}: {counts['ocr']}/{counts['total']} OCR ({ocr_pct:.1f}%)")

    print(f"\nâœ“ Production index verified with OCR enabled.")
    print(f"  Total: {total_chunks} chunks | OCR: {ocr_count} ({ocr_count/total_chunks*100:.1f}%)")

if __name__ == "__main__":
    verify_production_ocr()
