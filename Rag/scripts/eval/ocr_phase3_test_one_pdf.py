#!/usr/bin/env python
"""Test OCR with one PDF file."""
from pathlib import Path
from rag.config import get_settings
from rag.ingestion import ingest_documents

settings = get_settings()
print(f"OCR Enabled: {settings.ocr_enabled}")

# Test just one small PDF
test_file = settings.pdf_dir / "attention-is-all-you-need-Paper.pdf"
print(f"Testing file: {test_file}")
print(f"File exists: {test_file.exists()}")

result = ingest_documents(settings=settings, paths=[test_file], manifest=None)

print(f"\nIngestion Result:")
print(f"  Total documents: {len(result.documents)}")

# Check for OCR metadata
ocr_count = 0
for doc in result.documents:
    if doc.metadata.get("ocr"):
        ocr_count += 1
        print(f"    OCR doc: page {doc.metadata.get('page')}, confidence {doc.metadata.get('ocr_confidence')}")

print(f"  Total with OCR: {ocr_count}")

# Sample all document metadata
print(f"\nAll metadata keys from first document:")
if result.documents:
    print(f"  {list(result.documents[0].metadata.keys())}")
