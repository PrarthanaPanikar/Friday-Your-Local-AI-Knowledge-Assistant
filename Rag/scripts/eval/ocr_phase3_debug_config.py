#!/usr/bin/env python
"""Debug config reading."""
import os
from rag.config import get_settings

print(f"RAG_OCR_ENABLED env var: {os.environ.get('RAG_OCR_ENABLED', 'NOT SET')}")
print(f"RAG_CHUNK_SIZE env var: {os.environ.get('RAG_CHUNK_SIZE', 'NOT SET')}")

settings = get_settings()
print(f"\nSettings object:")
print(f"  ocr_enabled: {settings.ocr_enabled}")
print(f"  chunk_size: {settings.chunk_size}")
print(f"  chunk_overlap: {settings.chunk_overlap}")
print(f"  collection_name: {settings.collection_name}")
print(f"  vector_store_dir: {settings.vector_store_dir}")
