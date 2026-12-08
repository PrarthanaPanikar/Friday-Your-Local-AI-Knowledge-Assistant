#!/usr/bin/env python
"""
Phase 3: Production OCR Verification (corrected)
Verifies the production index contains OCR chunks after re-indexing with OCR enabled.
"""
import chromadb
from pathlib import Path

VECTOR_STORE_DIR = Path(__file__).parent / "vector_store"
COLLECTION_NAME = "rag_documents"

def verify_production_ocr():
    """Verify OCR chunks in production index."""

    # Connect to production vector store (new Chroma client)
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    total_chunks = collection.count()
    print(f"\n[Production Index] Total chunks: {total_chunks}")

    # Query for OCR chunks (metadata contains ocr=True, NOT ocr_source)
    all_chunks = collection.get(include=["metadatas"])

    ocr_chunks = []
    for chunk_id, metadata in zip(all_chunks["ids"], all_chunks["metadatas"]):
        if metadata.get("ocr") == True or metadata.get("ocr") == "True":
            ocr_chunks.append((chunk_id, metadata))

    ocr_count = len(ocr_chunks)
    print(f"[Production Index] OCR chunks: {ocr_count}")

    # Sample OCR metadata
    if ocr_count > 0:
        print(f"\n[Sample OCR Chunks]")
        for i, (chunk_id, metadata) in enumerate(ocr_chunks[:5]):
            print(f"\n  Chunk {i+1}: {chunk_id}")
            print(f"    Source: {metadata.get('source', 'N/A')}")
            print(f"    OCR: {metadata.get('ocr', 'N/A')}")
            print(f"    OCR Confidence: {metadata.get('ocr_confidence', 'N/A')}")
            print(f"    Page: {metadata.get('page', 'N/A')}")

    # Breakdown by PDF
    print(f"\n[OCR by PDF]")
    pdf_ocr_count = {}
    for metadata in all_chunks["metadatas"]:
        source = metadata.get("source", "unknown")
        is_ocr = metadata.get("ocr") == True or metadata.get("ocr") == "True"
        if source not in pdf_ocr_count:
            pdf_ocr_count[source] = {"total": 0, "ocr": 0}
        pdf_ocr_count[source]["total"] += 1
        if is_ocr:
            pdf_ocr_count[source]["ocr"] += 1

    for source, counts in sorted(pdf_ocr_count.items()):
        ocr_pct = (counts["ocr"] / counts["total"] * 100) if counts["total"] > 0 else 0
        print(f"  {source}: {counts['ocr']}/{counts['total']} OCR ({ocr_pct:.1f}%)")

    print(f"\nProduction index verified.")
    if ocr_count > 0:
        print(f"  Total: {total_chunks} chunks | OCR: {ocr_count} ({ocr_count/total_chunks*100:.1f}%)")
    else:
        print(f"  WARNING: No OCR chunks found â€” OCR may not have been triggered during ingestion")

if __name__ == "__main__":
    verify_production_ocr()
