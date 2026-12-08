"""Stage 1 tests: project layout, configuration, path handling, dependency files."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from rag.config import Settings, find_project_root, get_settings
from rag.utils import relative_posix_path

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- layout ----
def test_project_root_contains_pyproject():
    assert (find_project_root() / "pyproject.toml").is_file()


def test_expected_folders_exist():
    for name in ("data/pdf", "data/text_files", "data/processed", "vector_store",
                 "src/rag", "tests", "notebook"):
        assert (ROOT / name).is_dir(), f"missing folder: {name}"


def test_legacy_top_level_pdf_folder_is_gone():
    # PDFs were moved to data/pdf/ so the same file can never be loaded twice.
    assert not (ROOT / "pdf").exists()


def test_pdfs_are_in_data_pdf_and_look_like_pdfs():
    pdfs = sorted((ROOT / "data" / "pdf").glob("*.pdf"))
    assert len(pdfs) == 5
    for pdf in pdfs:
        assert pdf.read_bytes()[:5] == b"%PDF-", f"{pdf.name} is not a PDF"


def test_no_virtualenv_or_generated_files_in_project_tree():
    # .venv is excluded when the project is delivered; it must also be git-ignored.
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".venv/", "vector_store/*", "__pycache__/", ".ipynb_checkpoints/"):
        assert pattern in gitignore


# ---------------------------------------------------------------- config ----
def test_default_paths_are_anchored_to_project_root(monkeypatch):
    for var in ("RAG_DATA_DIR", "RAG_PDF_DIR", "RAG_TEXT_DIR",
                "RAG_PROCESSED_DIR", "RAG_VECTOR_STORE_DIR"):
        monkeypatch.delenv(var, raising=False)
    s = get_settings()
    assert s.pdf_dir == s.project_root / "data" / "pdf"
    assert s.text_dir == s.project_root / "data" / "text_files"
    assert s.vector_store_dir == s.project_root / "vector_store"


def test_paths_do_not_depend_on_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert get_settings().pdf_dir.is_dir()


def test_default_values_match_requirements():
    s = get_settings()
    assert (s.chunk_size, s.chunk_overlap, s.top_k) == (300, 50, 4)
    assert s.embedding_model_name.endswith("all-MiniLM-L6-v2")


def test_environment_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "1000")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "200")
    monkeypatch.setenv("RAG_TOP_K", "6")
    monkeypatch.setenv("RAG_VECTOR_STORE_DIR", str(tmp_path / "store"))
    s = get_settings()
    assert (s.chunk_size, s.chunk_overlap, s.top_k) == (1000, 200, 6)
    assert s.vector_store_dir == tmp_path / "store"


def test_relative_env_path_is_anchored_to_project_root(monkeypatch):
    monkeypatch.setenv("RAG_VECTOR_STORE_DIR", "my_store")
    s = get_settings()
    assert s.vector_store_dir == s.project_root / "my_store"


@pytest.mark.parametrize("kwargs", [
    {"chunk_size": 0},
    {"chunk_size": 100, "chunk_overlap": 100},
    {"chunk_size": 100, "chunk_overlap": 150},
    {"chunk_overlap": -1},
    {"top_k": 0},
    {"embedding_batch_size": 0},
    {"low_text_page_ratio": 1.5},
    {"collection_name": "  "},
])
def test_invalid_settings_are_rejected(kwargs):
    base = get_settings()
    with pytest.raises(ValueError):
        Settings(**{**base.__dict__, **kwargs})


def test_non_integer_env_value_gives_clear_error(monkeypatch):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "lots")
    with pytest.raises(ValueError, match="RAG_CHUNK_SIZE"):
        get_settings()


def test_ensure_directories_creates_missing_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("RAG_VECTOR_STORE_DIR", str(tmp_path / "vs"))
    s = get_settings()
    s.ensure_directories()
    assert s.pdf_dir.is_dir() and s.text_dir.is_dir()
    assert s.processed_dir.is_dir() and s.vector_store_dir.is_dir()


# ----------------------------------------------------------------- paths ----
def test_relative_posix_path_normalises_windows_paths():
    got = relative_posix_path(r"C:\proj\data\text_files\ml_intro.txt", r"C:\proj")
    assert got == "data/text_files/ml_intro.txt"


def test_relative_posix_path_posix_input():
    assert relative_posix_path("/a/b/data/x.txt", "/a/b") == "data/x.txt"


def test_relative_posix_path_outside_root_never_leaks_absolute_path():
    assert relative_posix_path(r"D:\secret\folder\file.txt", r"C:\proj") == "file.txt"


def test_no_hardcoded_user_paths_in_source():
    pattern = re.compile(r"(?i)([a-z]:\\+users|/home/|/users/|onedrive)")
    for py in (ROOT / "src").rglob("*.py"):
        assert not pattern.search(py.read_text(encoding="utf-8")), f"hard-coded path in {py}"


# ------------------------------------------------------ dependency files ----
def _names(lines):
    out = set()
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(re.split(r"[<>=!~\[ ;]", line, maxsplit=1)[0].lower())
    return out


def test_requirements_txt_matches_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    runtime = _names(project["project"]["dependencies"])
    dev = _names(project["dependency-groups"]["dev"])
    req = _names((ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines())
    assert req == runtime | dev


def test_requirements_txt_uses_unix_line_endings():
    assert b"\r\n" not in (ROOT / "requirements.txt").read_bytes()


# ------------------------------------------------- python-version policy ----
def test_requires_python_allows_the_documented_312_fallback():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["requires-python"] == ">=3.12"


def test_lockfile_and_python_version_file_agree_with_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert lock["requires-python"] == project["project"]["requires-python"]
    # The default interpreter (.python-version) must satisfy requires-python.
    default = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    major, minor = (int(x) for x in default.split(".")[:2])
    assert (major, minor) >= (3, 12)


def test_gitignore_covers_a_separate_fallback_venv():
    assert ".venv*/" in (ROOT / ".gitignore").read_text(encoding="utf-8")
