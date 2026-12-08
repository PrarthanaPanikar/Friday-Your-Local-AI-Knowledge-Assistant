"""RAG pipeline package."""


def main() -> None:
    """Console entry point (``rag`` command): show where the pipeline looks for data.

    This replaces the ``uv init`` placeholder that printed "Hello from rag!".
    The same function name is kept so ``[project.scripts] rag = "rag:main"``
    in pyproject.toml keeps working.
    """
    from rag.config import get_settings

    settings = get_settings()
    print(f"Project root : {settings.project_root}")
    for label, directory in (
        ("PDF folder", settings.pdf_dir),
        ("Text folder", settings.text_dir),
        ("Processed", settings.processed_dir),
        ("Vector store", settings.vector_store_dir),
    ):
        exists = "ok" if directory.is_dir() else "MISSING"
        print(f"{label:<13}: {directory}  [{exists}]")
    pdfs = sorted(settings.pdf_dir.glob("*.pdf")) if settings.pdf_dir.is_dir() else []
    print(f"PDF files found: {len(pdfs)}")
