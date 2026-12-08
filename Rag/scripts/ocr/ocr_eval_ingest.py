"""
OCR Evaluation Ingestion Script

Ingests ONLY AICTE-AI_MLPPT.pdf into a temporary OCR-enabled collection.
- Uses .env.ocr_eval configuration (OCR enabled, isolated collection)
- Does NOT modify production index
- Does NOT touch production settings
- Creates fresh temporary collection: rag_documents_ocr_eval
- Results stored in: vector_store_ocr_eval
"""

import sys
import os
from pathlib import Path

# Ensure we're in the right directory
script_dir = Path(__file__).parent
os.chdir(script_dir)

# Configure environment for OCR evaluation
os.environ["RAG_OCR_ENABLED"] = "true"
os.environ["RAG_COLLECTION"] = "rag_documents_ocr_eval"
os.environ["RAG_VECTOR_STORE_DIR"] = str(script_dir / "vector_store_ocr_eval")
os.environ["RAG_CHUNK_SIZE"] = "300"
os.environ["RAG_CHUNK_OVERLAP"] = "50"
os.environ["TESSERACT_CMD"] = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Import after environment is set
from rag.config import get_settings
from rag.pipeline import run_pipeline

print("=" * 70)
print("OCR Evaluation Ingestion")
print("=" * 70)
print()

# Display configuration
settings = get_settings()
print("Configuration:")
print(f"  OCR Enabled: {settings.ocr_enabled}")
print(f"  Collection: {settings.collection_name}")
print(f"  Vector Store: {settings.vector_store_dir}")
print(f"  Chunk Size: {settings.chunk_size}")
print(f"  Chunk Overlap: {settings.chunk_overlap}")
print(f"  Tesseract CMD: {os.environ.get('TESSERACT_CMD', 'NOT SET')}")
print()

# Verify AICTE file exists
aicte_path = settings.pdf_dir / "AICTE-AI_MLPPT.pdf"
if not aicte_path.exists():
    print(f"ERROR: File not found: {aicte_path}")
    sys.exit(1)

print(f"Target file: {aicte_path}")
print(f"File size: {aicte_path.stat().st_size / 1024 / 1024:.2f} MB")
print()

# Verify vector store directory doesn't exist yet (fresh eval)
if settings.vector_store_dir.exists():
    print(f"WARNING: Evaluation vector store already exists: {settings.vector_store_dir}")
    print(f"If you want a fresh evaluation, delete this directory first:")
    print(f"  Remove-Item -Recurse -Force {settings.vector_store_dir}")
    print()

# Run ingestion for AICTE file only
print("Starting OCR-enabled ingestion...")
print()

try:
    result = run_pipeline(
        paths=[aicte_path],  # ONLY ingest AICTE file
        force_reindex=True,  # Force reindex for fresh evaluation (not production)
    )

    print()
    print("=" * 70)
    print("Ingestion Results")
    print("=" * 70)
    print(f"Files processed: {result.total_files_seen}")
    print(f"Files loaded: {result.loaded}")
    print(f"Files unchanged: {result.unchanged}")
    print(f"Files skipped: {result.skipped}")
    print(f"Documents cleaned: {result.documents_cleaned}")
    print(f"Chunks produced: {result.chunks_produced}")
    print(f"Chunks indexed: {result.chunks_indexed}")
    print()

    if result.chunks_indexed > 0:
        print("SUCCESS: OCR evaluation collection created with AICTE-AI_MLPPT.pdf")
        print()
        print("Next steps:")
        print("  1. Inspect metadata: python ocr_eval_inspect.py")
        print("  2. Test retrieval: python ocr_eval_test_retrieval.py")
        print("  3. Connect Friday: Configure backend to use rag_documents_ocr_eval")
    else:
        print("FAILURE: No chunks indexed")
        sys.exit(1)

except Exception as e:
    print(f"ERROR during ingestion: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
