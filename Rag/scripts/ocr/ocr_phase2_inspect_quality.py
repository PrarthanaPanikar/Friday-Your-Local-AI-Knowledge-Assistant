"""
OCR Phase 2 â€” Quality Inspection

Inspects all OCR-generated chunks to identify:
- OCR extraction quality
- Errors and artifacts
- Text coverage
- Character accuracy issues
"""

import sys
import os
from pathlib import Path
import sqlite3

os.environ["RAG_COLLECTION"] = "rag_documents_ocr_eval"
os.environ["RAG_VECTOR_STORE_DIR"] = str(Path(__file__).parent / "vector_store_ocr_eval")

from rag.config import get_settings

print("=" * 80)
print("OCR Phase 2 â€” Quality Inspection")
print("=" * 80)
print()

settings = get_settings()
db_path = settings.vector_store_dir / "chroma.sqlite3"

if not db_path.exists():
    print(f"ERROR: Evaluation collection not found")
    sys.exit(1)

conn = sqlite3.connect(str(db_path))
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

# Get all OCR chunks
print("Retrieving all OCR-extracted chunks...")
print()

cursor.execute("""
    SELECT em1.id,
           (SELECT string_value FROM embedding_metadata WHERE id = em1.id AND key = 'page') as page,
           (SELECT string_value FROM embedding_metadata WHERE id = em1.id AND key = 'chunk_id') as chunk_id,
           (SELECT string_value FROM embedding_metadata WHERE id = em1.id AND key = 'chroma:document') as text,
           (SELECT bool_value FROM embedding_metadata WHERE id = em1.id AND key = 'ocr') as is_ocr,
           (SELECT string_value FROM embedding_metadata WHERE id = em1.id AND key = 'ocr_confidence') as ocr_conf
    FROM embeddings e
    JOIN embedding_metadata em1 ON e.id = em1.id
    WHERE em1.key = 'ocr' AND em1.bool_value = 1
    GROUP BY em1.id
    ORDER BY page, chunk_id
""")

ocr_chunks = cursor.fetchall()

print(f"=" * 80)
print(f"Found {len(ocr_chunks)} OCR-extracted chunks")
print("=" * 80)
print()

# Categorize by page ranges
page_ranges = {
    "Pages 1-10": [],
    "Pages 11-20": [],
    "Pages 21-30": [],
    "Pages 31-40": [],
    "Pages 41-50": [],
    "Pages 51-60": [],
    "Pages 61-99": [],
}

for chunk in ocr_chunks:
    page = int(chunk["page"]) if chunk["page"] else 0
    if page <= 10:
        page_ranges["Pages 1-10"].append(chunk)
    elif page <= 20:
        page_ranges["Pages 11-20"].append(chunk)
    elif page <= 30:
        page_ranges["Pages 21-30"].append(chunk)
    elif page <= 40:
        page_ranges["Pages 31-40"].append(chunk)
    elif page <= 50:
        page_ranges["Pages 41-50"].append(chunk)
    elif page <= 60:
        page_ranges["Pages 51-60"].append(chunk)
    else:
        page_ranges["Pages 61-99"].append(chunk)

# Show distribution
print("OCR Chunks by Page Range:")
print("-" * 80)
for range_name, chunks in page_ranges.items():
    if chunks:
        print(f"{range_name}: {len(chunks)} chunk(s)")

print()
print("=" * 80)
print("Sample OCR-Extracted Chunks (Detailed)")
print("=" * 80)
print()

# Show samples from different page ranges
samples_shown = 0
max_samples = 20

for range_name, chunks in page_ranges.items():
    if not chunks or samples_shown >= max_samples:
        continue

    # Show first chunk from this range
    chunk = chunks[0]
    page = chunk["page"]
    chunk_id = chunk["chunk_id"]
    text = chunk["text"]
    ocr_conf = chunk["ocr_conf"]

    samples_shown += 1

    print(f"Sample {samples_shown}: {range_name}")
    print(f"  Page: {page}")
    print(f"  Chunk ID: {chunk_id}")
    print(f"  OCR Confidence: {ocr_conf}%")
    print(f"  Text length: {len(text)} chars")
    print(f"  Text preview:")

    # Show text with line breaks
    text_lines = text.split('\n')
    for line in text_lines[:5]:  # First 5 lines
        line_stripped = line.strip()
        if line_stripped:
            print(f"    {line_stripped}")

    if len(text_lines) > 5:
        print(f"    ... ({len(text_lines) - 5} more lines)")

    print()

# Quality assessment summary
print()
print("=" * 80)
print("OCR Quality Observations")
print("=" * 80)
print()

# Analyze text characteristics
error_indicators = {
    "Single characters": 0,
    "Numbers only": 0,
    "Very short (<30 chars)": 0,
    "Contains 'NO' words": 0,
    "Contains 'YES' words": 0,
    "Looks like table data": 0,
    "Contains special math symbols": 0,
}

for chunk in ocr_chunks:
    text = chunk["text"]

    if len(text) < 30:
        error_indicators["Very short (<30 chars)"] += 1
    if text.count(' ') == 0:
        error_indicators["Single characters"] += 1
    if text.replace(' ', '').replace('\n', '').isdigit():
        error_indicators["Numbers only"] += 1
    if 'NO' in text or 'No' in text:
        error_indicators["Contains 'NO' words"] += 1
    if 'YES' in text or 'Yes' in text:
        error_indicators["Contains 'YES' words"] += 1
    if ('|' in text or 'â”€' in text) and text.count(' ') > 5:
        error_indicators["Looks like table data"] += 1
    if any(c in text for c in ['âˆ‘', 'âˆ«', 'âˆš', 'âˆ‚', 'Â±', 'â‰ˆ', 'â‰ ', 'â†’']):
        error_indicators["Contains special math symbols"] += 1

print("Text characteristic distribution:")
for indicator, count in error_indicators.items():
    pct = (count / len(ocr_chunks) * 100) if ocr_chunks else 0
    print(f"  {indicator}: {count} ({pct:.1f}%)")

print()
print("=" * 80)
print("OCR Confidence Distribution")
print("=" * 80)
print()

confidence_ranges = {
    "90-100%": 0,
    "80-89%": 0,
    "70-79%": 0,
    "60-69%": 0,
    "<60%": 0,
}

for chunk in ocr_chunks:
    conf_str = chunk["ocr_conf"]
    if conf_str:
        try:
            conf = float(conf_str)
            if conf >= 90:
                confidence_ranges["90-100%"] += 1
            elif conf >= 80:
                confidence_ranges["80-89%"] += 1
            elif conf >= 70:
                confidence_ranges["70-79%"] += 1
            elif conf >= 60:
                confidence_ranges["60-69%"] += 1
            else:
                confidence_ranges["<60%"] += 1
        except:
            pass

print("Confidence score distribution:")
for range_name, count in confidence_ranges.items():
    pct = (count / len(ocr_chunks) * 100) if ocr_chunks else 0
    print(f"  {range_name}: {count} ({pct:.1f}%)")

conn.close()

print()
print("=" * 80)
print("Next: Run test questions against OCR collection")
print("=" * 80)
