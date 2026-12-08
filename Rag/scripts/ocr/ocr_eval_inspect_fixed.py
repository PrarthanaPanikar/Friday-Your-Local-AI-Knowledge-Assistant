"""
OCR Evaluation Collection Inspector - Fixed for boolean OCR metadata

Inspects the temporary OCR-enabled collection (rag_documents_ocr_eval)
to verify OCR chunks, metadata, and extracted text.
"""

import sys
import os
from pathlib import Path
import sqlite3
from collections import defaultdict

# Configure for OCR evaluation collection
os.environ["RAG_COLLECTION"] = "rag_documents_ocr_eval"
os.environ["RAG_VECTOR_STORE_DIR"] = str(Path(__file__).parent / "vector_store_ocr_eval")

from rag.config import get_settings

print("=" * 70)
print("OCR Evaluation Collection Inspector")
print("=" * 70)
print()

settings = get_settings()
db_path = settings.vector_store_dir / "chroma.sqlite3"

if not db_path.exists():
    print(f"ERROR: Evaluation collection not found at {db_path}")
    print("Please run ocr_eval_ingest.py first")
    sys.exit(1)

print(f"Database: {db_path}")
print()

conn = sqlite3.connect(str(db_path))
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

# Total chunks
cursor.execute("SELECT COUNT(*) as cnt FROM embeddings;")
total_chunks = cursor.fetchone()["cnt"]

print("=" * 70)
print("Collection Summary")
print("=" * 70)
print(f"Total chunks: {total_chunks}")
print()

# OCR metadata analysis (fixed for boolean storage)
print("=" * 70)
print("OCR Metadata Analysis")
print("=" * 70)

cursor.execute("""
    SELECT bool_value, COUNT(*) as cnt
    FROM embedding_metadata
    WHERE key = 'ocr'
    GROUP BY bool_value
""")

ocr_rows = cursor.fetchall()
ocr_true_count = 0
ocr_false_count = 0

for row in ocr_rows:
    val = row["bool_value"]
    cnt = row["cnt"]
    if val is None:
        print(f"  OCR=NULL: {cnt} chunks")
    elif val == 1:
        print(f"  OCR=true: {cnt} chunks")
        ocr_true_count = cnt
    elif val == 0:
        print(f"  OCR=false: {cnt} chunks")
        ocr_false_count = cnt

# Count chunks without OCR metadata
cursor.execute("""
    SELECT COUNT(DISTINCT e.id) as cnt
    FROM embeddings e
    LEFT JOIN embedding_metadata m ON e.id = m.id AND m.key = 'ocr'
    WHERE m.id IS NULL
""")
ocr_absent_count = cursor.fetchone()["cnt"]

print(f"  OCR metadata absent: {ocr_absent_count}")
print()

print("Summary:")
print(f"  Chunks with OCR=true: {ocr_true_count}")
print(f"  Chunks with OCR=false: {ocr_false_count}")
print(f"  Chunks without OCR metadata: {ocr_absent_count}")
print(f"  Total accounted: {ocr_true_count + ocr_false_count + ocr_absent_count}")
print()

# Detailed OCR information
if ocr_true_count > 0:
    print("=" * 70)
    print("OCR-Extracted Chunks (OCR=true)")
    print("=" * 70)

    cursor.execute("""
        SELECT e.id
        FROM embeddings e
        JOIN embedding_metadata m ON e.id = m.id
        WHERE m.key = 'ocr' AND m.bool_value = 1
        LIMIT 5
    """)

    ocr_chunk_ids = [row[0] for row in cursor.fetchall()]

    for idx, chunk_id in enumerate(ocr_chunk_ids, 1):
        cursor.execute("""
            SELECT key, string_value, int_value, bool_value
            FROM embedding_metadata
            WHERE id = ?
            ORDER BY key
        """, (chunk_id,))

        metadata = {}
        for row in cursor.fetchall():
            key = row["key"]
            if row["string_value"]:
                metadata[key] = row["string_value"]
            elif row["int_value"] is not None:
                metadata[key] = row["int_value"]
            elif row["bool_value"] is not None:
                metadata[key] = bool(row["bool_value"])

        page = metadata.get("page", "N/A")
        ocr_conf = metadata.get("ocr_confidence", "N/A")

        print(f"\nChunk {idx} (ID={chunk_id}):")
        print(f"  page: {page}")
        print(f"  ocr_confidence: {ocr_conf}")
        print(f"  chunk_id: {metadata.get('chunk_id', 'N/A')}")

        # Get document text
        cursor.execute("""
            SELECT string_value
            FROM embedding_metadata
            WHERE id = ? AND key = 'chroma:document'
        """, (chunk_id,))

        doc_row = cursor.fetchone()
        if doc_row:
            text = doc_row["string_value"]
            print(f"  text: {text[:150]}..." if len(text) > 150 else f"  text: {text}")

# Source summary
print()
print("=" * 70)
print("By Source")
print("=" * 70)

cursor.execute("""
    SELECT string_value, COUNT(*) as cnt
    FROM embedding_metadata
    WHERE key = 'source'
    GROUP BY string_value
""")

for row in cursor.fetchall():
    source = row["string_value"]
    file_name = Path(source).name
    print(f"\n{file_name}")
    print(f"  chunks: {row['cnt']}")

    # Count OCR chunks for this source
    cursor.execute("""
        SELECT COUNT(*) as cnt
        FROM embedding_metadata m1
        WHERE m1.key = 'ocr' AND m1.bool_value = 1
        AND m1.id IN (
            SELECT m2.id FROM embedding_metadata m2
            WHERE m2.key = 'source' AND m2.string_value = ?
        )
    """, (source,))

    ocr_count = cursor.fetchone()["cnt"]
    print(f"  with OCR=true: {ocr_count}")

# Page distribution
print()
print("=" * 70)
print("Page Distribution")
print("=" * 70)

cursor.execute("""
    SELECT int_value, COUNT(*) as cnt
    FROM embedding_metadata
    WHERE key = 'page'
    GROUP BY int_value
    ORDER BY int_value
""")

pages = cursor.fetchall()
if pages:
    print(f"Pages indexed: {len(pages)}")
    if len(pages) <= 20:
        for row in pages:
            page_num = row["int_value"]
            cnt = row["cnt"]
            print(f"  Page {page_num}: {cnt} chunk(s)")
    else:
        print(f"  Pages 1-{pages[-1]['int_value']} (sample: {len(pages)} unique pages)")

conn.close()

print()
print("=" * 70)
if ocr_true_count > 0:
    print(f"SUCCESS: OCR evaluation successful: {ocr_true_count} chunks with OCR=true")
else:
    print("WARNING: No chunks with OCR=true found")
    print("   This may indicate:")
    print("   1. All pages have sufficient native text")
    print("   2. No pages with embedded images")
    print("   3. OCR failed confidence threshold")
print("=" * 70)
