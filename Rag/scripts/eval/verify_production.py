#!/usr/bin/env python
"""Quick verification that production index is intact."""
from rag.vector_store import get_vector_store

store = get_vector_store()
info = store.get_collection_info()
print(f"Production index: {info['count']} chunks")
print(f"Collection: {info['name']}")
print(f"Location: {info['vector_store_dir']}")
