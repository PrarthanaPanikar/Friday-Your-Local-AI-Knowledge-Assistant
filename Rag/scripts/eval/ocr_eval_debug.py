import sqlite3
from pathlib import Path
import os

os.environ["RAG_COLLECTION"] = "rag_documents_ocr_eval"
os.environ["RAG_VECTOR_STORE_DIR"] = str(Path(__file__).parent / "vector_store_ocr_eval")

from rag.config import get_settings

settings = get_settings()
db_path = settings.vector_store_dir / "chroma.sqlite3"

conn = sqlite3.connect(str(db_path))
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

# Get a sample chunk with OCR metadata
cursor.execute("""
    SELECT em.id, em.key, em.string_value, em.int_value, em.bool_value
    FROM embedding_metadata em
    WHERE em.key IN ('ocr', 'ocr_confidence', 'page')
    LIMIT 20
""")

for row in cursor.fetchall():
    print(f"ID={row['id']}, key={row['key']}, string={row['string_value']}, int={row['int_value']}, bool={row['bool_value']}")

conn.close()
