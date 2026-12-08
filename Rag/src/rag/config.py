"""Central configuration for the RAG pipeline.

Every tunable value lives here, so the other modules never hard-code paths or
numbers. Paths are resolved from the *project root* (the folder containing
``pyproject.toml``), NOT from the current working directory. That is what fixes
the notebook bug where ``../data/pdf`` pointed at the wrong place depending on
where the notebook was launched.

Any setting can be overridden with an environment variable, for example in
PowerShell::

    $env:RAG_CHUNK_SIZE = "1000"
    $env:RAG_VECTOR_STORE_DIR = "D:\\rag_store"
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# File types the ingestion stage knows how to read.
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".docx")

# Tried in order: paragraph break, line break, sentence end, word, character.
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


def find_project_root() -> Path:
    """Return the project root folder.

    Order of precedence:
    1. ``RAG_PROJECT_ROOT`` environment variable.
    2. The nearest parent of this file that contains ``pyproject.toml``.
    3. The current working directory (last resort).
    """
    override = os.environ.get("RAG_PROJECT_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


def _env_path(name: str, default: Path, root: Path) -> Path:
    """Read a path from the environment; relative values are anchored at ``root``."""
    raw = os.environ.get(name)
    if not raw:
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    """Read a float from the environment; raises ValueError on bad input."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean from the environment.  Truthy: '1', 'true', 'yes' (case-insensitive)."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class Settings:
    """Immutable bundle of every setting used by the pipeline."""

    # --- Locations ---------------------------------------------------------
    project_root: Path
    pdf_dir: Path
    text_dir: Path
    processed_dir: Path
    vector_store_dir: Path

    # --- Ingestion (Stage A) ----------------------------------------------
    supported_extensions: tuple[str, ...] = SUPPORTED_EXTENSIONS
    # A PDF page with fewer characters than this is treated as "low text"
    # (typically an image / slide / scanned page).
    min_chars_per_page: int = 50
    # If at least this fraction of a PDF's pages are low-text, the file is
    # reported as scanned or image-heavy.
    low_text_page_ratio: float = 0.3

    # --- Chunking (Stage C) -----------------------------------------------
    chunk_size: int = 800
    chunk_overlap: int = 150
    separators: tuple[str, ...] = DEFAULT_SEPARATORS

    # --- Embeddings (Stage D) ---------------------------------------------
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 32

    # --- Vector store and retrieval (Stages E, F) -------------------------
    collection_name: str = "rag_documents"
    top_k: int = 4

    # --- OCR (Stage A, Phase 6A â€” PDF pages only) -------------------------
    # Set RAG_OCR_ENABLED=true to activate.  Requires Tesseract >= 4.0 on
    # PATH and: uv sync --extra ocr
    ocr_enabled: bool = False
    # Render resolution for PyMuPDF page â†’ PIL image conversion.
    ocr_dpi: int = 300
    # Tesseract language code(s), e.g. "eng" or "eng+hin".
    ocr_language: str = "eng"
    # Per-word confidence threshold (0â€“100).  Words below this are excluded
    # from the accepted text and do not count toward mean_conf.
    ocr_min_confidence: int = 60
    # Minimum fraction of valid words that must pass ocr_min_confidence for
    # the page result to be trusted (0.0â€“1.0).  Prevents a few correct words
    # from hiding a mostly-gibberish OCR result.
    ocr_min_accept_ratio: float = 0.5

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {self.chunk_size}")
        if self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be >= 0, got {self.chunk_overlap}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})"
            )
        if self.top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {self.top_k}")
        if self.embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be > 0")
        if not 0.0 <= self.low_text_page_ratio <= 1.0:
            raise ValueError("low_text_page_ratio must be between 0 and 1")
        if not self.collection_name.strip():
            raise ValueError("collection_name must not be empty")
        if not 0 <= self.ocr_min_confidence <= 100:
            raise ValueError(
                f"ocr_min_confidence must be between 0 and 100, got {self.ocr_min_confidence}"
            )
        if self.ocr_dpi < 72:
            raise ValueError(f"ocr_dpi must be >= 72, got {self.ocr_dpi}")
        if not 0.0 <= self.ocr_min_accept_ratio <= 1.0:
            raise ValueError(
                f"ocr_min_accept_ratio must be between 0.0 and 1.0, "
                f"got {self.ocr_min_accept_ratio}"
            )

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from defaults plus any ``RAG_*`` environment overrides."""
        root = find_project_root()
        data_dir = _env_path("RAG_DATA_DIR", root / "data", root)
        return cls(
            project_root=root,
            pdf_dir=_env_path("RAG_PDF_DIR", data_dir / "pdf", root),
            text_dir=_env_path("RAG_TEXT_DIR", data_dir / "text_files", root),
            processed_dir=_env_path("RAG_PROCESSED_DIR", data_dir / "processed", root),
            vector_store_dir=_env_path("RAG_VECTOR_STORE_DIR", root / "vector_store", root),
            chunk_size=_env_int("RAG_CHUNK_SIZE", 800),
            chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 150),
            embedding_model_name=os.environ.get(
                "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            collection_name=os.environ.get("RAG_COLLECTION", "rag_documents"),
            top_k=_env_int("RAG_TOP_K", 4),
            ocr_enabled=_env_bool("RAG_OCR_ENABLED", False),
            ocr_dpi=_env_int("RAG_OCR_DPI", 300),
            ocr_language=os.environ.get("RAG_OCR_LANGUAGE", "eng"),
            ocr_min_confidence=_env_int("RAG_OCR_MIN_CONFIDENCE", 60),
            ocr_min_accept_ratio=_env_float("RAG_OCR_MIN_ACCEPT_RATIO", 0.5),
        )

    @property
    def input_dirs(self) -> tuple[Path, ...]:
        """Folders that ingestion scans for documents."""
        return (self.pdf_dir, self.text_dir)

    def ensure_directories(self) -> None:
        """Create the data / output folders if they do not exist yet."""
        for directory in (*self.input_dirs, self.processed_dir, self.vector_store_dir):
            directory.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Convenience accessor used by the rest of the package."""
    return Settings.from_env()
