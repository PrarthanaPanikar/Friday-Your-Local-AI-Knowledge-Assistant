#!/usr/bin/env python
"""Debug ingestion to see OCR behavior."""
from rag.config import get_settings
from rag.ingestion import ingest_documents

settings = get_settings()
print(f"Settings:")
print(f"  ocr_enabled: {settings.ocr_enabled}")
print(f"  min_chars_per_page: {settings.min_chars_per_page}")
print(f"  low_text_page_ratio: {settings.low_text_page_ratio}")

result = ingest_documents(settings=settings, paths=None, manifest=None)

print(f"\nIngestion Result:")
print(f"  Total documents: {len(result.documents)}")
print(f"  Total reports: {len(result.reports)}")

# Check for OCR metadata
ocr_count = 0
for doc in result.documents:
    if doc.metadata.get("ocr"):
        ocr_count += 1

print(f"  Documents with OCR metadata: {ocr_count}")

# Sample some documents
print(f"\nSample documents:")
for i, doc in enumerate(result.documents[:10]):
    print(f"\n  Doc {i}:")
    print(f"    Source: {doc.metadata.get('source')}")
    print(f"    Page: {doc.metadata.get('page')}")
    print(f"    OCR: {doc.metadata.get('ocr', False)}")
    print(f"    OCR Confidence: {doc.metadata.get('ocr_confidence', 'N/A')}")
    print(f"    Content (first 50 chars): {doc.page_content[:50]}")
