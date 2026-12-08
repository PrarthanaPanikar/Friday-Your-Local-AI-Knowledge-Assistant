"""Phase 3 end-to-end demonstration: RAG retrieval -> Ollama grounded answer.

Run from Friday/backend:
    uv run python scripts/demo_grounded_answer.py

Requires:
  * Ollama running with qwen3:1.7b
  * The RAG vector store built (uv run python -m rag.pipeline in Rag/,
    or this script will build it first for the text files).
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Make the RAG package importable (installed as editable path dep).
from rag.config import get_settings as get_rag_settings
from rag.pipeline import query_pipeline, run_pipeline
from rag.retrieval import build_context, build_source_references

from app.core.config import get_settings
from app.services.ollama_service import OllamaService, OllamaUnavailableError


def main() -> int:
    rag_settings = get_rag_settings()

    print("=== 1. Building the index (ingests data/text_files) ===")
    result = run_pipeline(paths=[rag_settings.text_dir], settings=rag_settings)
    print(
        f"    loaded={result.loaded} unchanged={result.unchanged} "
        f"chunks_indexed={result.chunks_indexed}"
    )
    if result.chunks_indexed == 0 and result.unchanged == 0:
        print("    (nothing new to index â€” using existing store)")

    print("\n=== 2. Retrieving context for the question ===")
    question = "What is supervised learning?"
    qr = query_pipeline(question, top_k=3, threshold=1.0)
    print(f"    chunks retrieved: {len(qr.chunks)}")
    print(f"    sources: {[s['file_name'] for s in qr.sources]}")

    print("\n=== 3. Generating grounded answer through Ollama ===")
    service = OllamaService(settings=get_settings())
    try:
        gen = service.generate_grounded_answer(
            question=question,
            context=qr.context,
            sources=qr.sources,
        )
    except OllamaUnavailableError as exc:
        print(f"    Ollama unavailable: {exc}")
        return 1

    print(f"    model: {gen.model} | eval_count: {gen.eval_count}")
    print("\n--- ANSWER ---")
    print(gen.answer)
    print("\n--- SOURCES ---")
    for s in gen.sources:
        pages = f", pages {s['pages']}" if s["pages"] else ""
        print(f"  {s['file_name']} ({s['file_type']}{pages})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
