# Rag Project â€” File Organization Audit

**Date:** 2026-12-08
**Status:** Read-only inspection, awaiting approval for reorganization

---

## 1. PERMANENT SOURCE CODE

### Location: `src/rag/`
Core pipeline modules (11 files, production code):
- `__init__.py` â€” Package init
- `config.py` â€” Settings management (RAG_* env vars)
- `ingestion.py` â€” Stage A: PDF/TXT/DOCX extraction + OCR control
- `cleaning.py` â€” Stage B: Text normalization
- `chunking.py` â€” Stage C: Document splitting
- `embeddings.py` â€” Stage D: Vector embeddings
- `vector_store.py` â€” Stage E: ChromaDB persistence
- `retrieval.py` â€” Stages F-G: Query + context assembly
- `pipeline.py` â€” Orchestrator (main entry point)
- `ocr.py` â€” OCR engine wrapper (Tesseract)
- `utils.py` â€” Helpers

**Risk:** None. These are immutable core modules. All relative paths use `Path(__file__).parent`, which is safe anywhere.

---

## 2. PERMANENT TESTS

### Location: `tests/`
Complete test suite (12 files):
- `helpers.py` â€” Shared fixtures
- `test_*.py` (10 files) â€” Unit tests for each module

**GitHub:** âœ… Commit all tests.

**Risk:** Minimal. Tests use relative paths anchored to project root (via `RAG_PROJECT_ROOT`).

---

## 3. USEFUL EVALUATION SCRIPTS

### Top-level `.py` files (Phase 1-3 evaluation)

**Phase 2 (Isolated OCR Evaluation):**
- `ocr_eval_ingest.py` â€” Ingests AICTE-AI_MLPPT.pdf to `rag_documents_ocr_eval` collection
- `ocr_eval_inspect_fixed.py` â€” Inspects OCR chunks from evaluation index
- `ocr_eval_test_retrieval.py` â€” Tests retrieval on evaluation index
- `ocr_phase2_inspect_quality.py` â€” Analyzes OCR text quality
- `ocr_phase2_test_questions.py` â€” Runs 12 semantic test questions

**Phase 3 (Production Verification):**
- `ocr_phase3_verify_corrected.py` â€” Verifies OCR in production index
- `ocr_phase3_inspect_chunks.py` â€” Samples production chunks

**Status:**
- Phase 2 scripts are valuable for regression testing OCR quality.
- Phase 3 scripts verify production activation (useful for monitoring).
- These scripts hardcode relative paths like `Path(__file__).parent / "vector_store_ocr_eval"` â€” safe if kept in root.

**Recommendation:** Move to `scripts/` or `tools/` subfolder to separate from source.

---

## 4. TEMPORARY DEBUGGING SCRIPTS

### Top-level `.py` files (Phase 3 debugging)

One-off debug scripts created during Phase 3 troubleshooting:
- `ocr_phase3_debug_config.py` â€” Checks config reading
- `ocr_phase3_debug_ingestion.py` â€” Traces ingestion flow (unused, hangs on OCR)
- `ocr_eval_debug.py` â€” Early debug script

**Status:** Temporary, low value post-deployment.

**Recommendation:** Archive to `archives/phase3_debug/` or delete.

---

## 5. FINAL REPORTS & OUTDATED REPORTS

### Top-level `.md` files
- `README.md` â€” Main project documentation (keep at root)

### JSON data
- `ocr_phase2_test_results.json` â€” Test results from Phase 2 (valuable baseline)

**Status:**
- Phase 2 test results are worth keeping as a historical record.
- No outdated reports found (only current README).

**Recommendation:** Keep `ocr_phase2_test_results.json` with Phase 2 scripts. Consider moving to `reports/` subfolder.

---

## 6. PRODUCTION CHROMADB

### Location: `vector_store/`
- **File:** `chroma.sqlite3` (11.8 MB)
- **Collection:** `rag_documents` (872 chunks with 430 OCR)
- **Status:** PRODUCTION â€” Live index for Friday backend
- **Last updated:** 2026-12-08 15:32:18 (re-indexed with OCR enabled)

**GitHub:** âŒ NEVER commit. Add to `.gitignore`.

**Risk:** HIGH. Deleting or moving breaks Friday backend connection.

---

## 7. TEMPORARY OCR EVALUATION DATABASES

### Location: `vector_store_ocr_eval/`
- **Size:** 1.1 MB
- **Collection:** `rag_documents_ocr_eval`
- **Purpose:** Phase 1-2 isolated testing (AICTE-AI_MLPPT.pdf only)
- **Status:** Superseded by production re-index (Phase 3)

**GitHub:** âŒ NEVER commit. Add to `.gitignore`.

**Risk:** MEDIUM. Useful for reproducing Phase 2 results, but not needed post-deployment. Safe to delete if disk space needed.

---

## 8. BACKUPS

### Location: `vector_store_backup_20261208_150730/`
- **Size:** 5.8 MB
- **Purpose:** Backup before Phase 3 re-indexing with OCR
- **Status:** Pre-OCR snapshot (474 chunks, OCR disabled)
- **Created:** 2026-12-08 15:07:30

**GitHub:** âŒ NEVER commit. Add to `.gitignore`.

**Risk:** LOW. Can be deleted once confident in production OCR index. Recommend keeping for 2 weeks as rollback insurance.

---

## 9. CONFIGURATION FILES

### Environment Files
- `.env` â€” Production (Friday + Rag)
- `.env.ocr_eval` â€” Phase 2 evaluation (uses `rag_documents_ocr_eval` collection)

**GitHub:** âŒ NEVER commit. Add to `.gitignore`.

**Secret Values:**
- `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe` (Windows path, local-only)
- None of the other RAG_* vars are secrets

**Risk:** HIGH. Committing `.env` exposes local paths and disables OCR on other machines.

### Other Config
- `pyproject.toml` â€” Package metadata (commit)
- `uv.lock` â€” Dependency lock (commit)
- `.python-version` â€” Python version (commit)
- `requirements.txt` â€” Legacy reqs (commit, though uv preferred)
- `.gitignore` â€” Must exclude `.env`, `vector_store*`, backups
- `README.md` â€” Documentation (commit)

---

## 10. BUILD & CACHE

### Location: `.pytest_cache/`, `.venv/`
- Generated by pytest and uv
- **GitHub:** âŒ NEVER commit. Already in `.gitignore` (verify).

**Risk:** None; safely regenerated on clone.

---

## 11. DATA

### Location: `data/`
- `data/pdf/` â€” 5 PDF files (input data for ingestion)
- `data/text_files/` â€” 2 TXT files (input data)
- `data/processed/ingestion_manifest.json` â€” Tracks which files were ingested

**GitHub:** âŒ PROBABLY NOT. Data files are large and can be sourced separately. Manifest is generated.

**Risk:** MEDIUM. If data is part of the repo, need to track. If external, exclude.

---

## 12. NOTEBOOKS

### Location: `notebook/`
- Jupyter notebooks (if any)

**Status:** Not inspected (directory may be empty or contain exploratory work).

**Recommendation:** Review for keepers vs. temporary work.

---

## PROPOSED FOLDER ORGANIZATION

```
Rag/
â”œâ”€â”€ src/rag/                          # Permanent source code
â”‚   â”œâ”€â”€ __init__.py
â”‚   â”œâ”€â”€ config.py
â”‚   â”œâ”€â”€ ingestion.py
â”‚   â”œâ”€â”€ ... (8 more core modules)
â”‚   â””â”€â”€ __pycache__/
â”œâ”€â”€ tests/                            # Permanent tests
â”‚   â”œâ”€â”€ helpers.py
â”‚   â”œâ”€â”€ test_*.py (10 files)
â”‚   â””â”€â”€ __pycache__/
â”œâ”€â”€ scripts/                          # Evaluation & monitoring scripts
â”‚   â”œâ”€â”€ phase2_ocr_evaluation/
â”‚   â”‚   â”œâ”€â”€ ocr_eval_ingest.py
â”‚   â”‚   â”œâ”€â”€ ocr_eval_inspect_fixed.py
â”‚   â”‚   â”œâ”€â”€ ocr_eval_test_retrieval.py
â”‚   â”‚   â”œâ”€â”€ ocr_phase2_inspect_quality.py
â”‚   â”‚   â”œâ”€â”€ ocr_phase2_test_questions.py
â”‚   â”‚   â””â”€â”€ ocr_phase2_test_results.json
â”‚   â”œâ”€â”€ phase3_production_verify/
â”‚   â”‚   â”œâ”€â”€ ocr_phase3_verify_corrected.py
â”‚   â”‚   â””â”€â”€ ocr_phase3_inspect_chunks.py
â”‚   â””â”€â”€ archives/
â”‚       â””â”€â”€ phase3_debug/
â”‚           â”œâ”€â”€ ocr_phase3_debug_config.py
â”‚           â”œâ”€â”€ ocr_phase3_debug_ingestion.py
â”‚           â””â”€â”€ ocr_eval_debug.py
â”œâ”€â”€ data/                             # Input documents (PDF/TXT)
â”‚   â”œâ”€â”€ pdf/
â”‚   â”œâ”€â”€ text_files/
â”‚   â””â”€â”€ processed/
â”‚       â””â”€â”€ ingestion_manifest.json
â”œâ”€â”€ vector_store/                     # Production (NEVER move)
â”‚   â”œâ”€â”€ chroma.sqlite3
â”‚   â””â”€â”€ ...
â”œâ”€â”€ backups/                          # Optional: for vector_store backups
â”‚   â””â”€â”€ vector_store_backup_20261208_150730/
â”œâ”€â”€ .env                              # Production config (NB: .gitignore)
â”œâ”€â”€ .env.ocr_eval                     # Phase 2 config (NB: .gitignore)
â”œâ”€â”€ pyproject.toml                    # Package metadata
â”œâ”€â”€ uv.lock                           # Dependency lock
â”œâ”€â”€ requirements.txt                  # Legacy
â”œâ”€â”€ .python-version                   # Python version
â”œâ”€â”€ .gitignore                        # Must exclude .env, vector_store*
â”œâ”€â”€ README.md                         # Main docs
â””â”€â”€ [optional: docs/]                 # Architecture, design docs
```

---

## REORGANIZATION PLAN

| Current Path | Proposed Destination | Reason | Risk |
|---|---|---|---|
| `ocr_eval_ingest.py` | `scripts/phase2_ocr_evaluation/ocr_eval_ingest.py` | Keeps evaluation scripts grouped; easier to maintain | LOW: Script uses `Path(__file__).parent` for relative paths; safe if entire `scripts/` moved together |
| `ocr_eval_inspect_fixed.py` | `scripts/phase2_ocr_evaluation/ocr_eval_inspect_fixed.py` | Ditto | LOW |
| `ocr_eval_test_retrieval.py` | `scripts/phase2_ocr_evaluation/ocr_eval_test_retrieval.py` | Ditto | LOW |
| `ocr_phase2_inspect_quality.py` | `scripts/phase2_ocr_evaluation/ocr_phase2_inspect_quality.py` | Ditto | LOW |
| `ocr_phase2_test_questions.py` | `scripts/phase2_ocr_evaluation/ocr_phase2_test_questions.py` | Ditto | LOW |
| `ocr_phase2_test_results.json` | `scripts/phase2_ocr_evaluation/ocr_phase2_test_results.json` | Keeps test data with test scripts | LOW |
| `ocr_phase3_verify_corrected.py` | `scripts/phase3_production_verify/ocr_phase3_verify_corrected.py` | Production monitoring script; useful for post-deployment checks | LOW |
| `ocr_phase3_inspect_chunks.py` | `scripts/phase3_production_verify/ocr_phase3_inspect_chunks.py` | Ditto | LOW |
| `ocr_phase3_debug_config.py` | `scripts/archives/phase3_debug/ocr_phase3_debug_config.py` | Temporary debug; archive for reference | VERY LOW |
| `ocr_phase3_debug_ingestion.py` | `scripts/archives/phase3_debug/ocr_phase3_debug_ingestion.py` | Temporary debug; archive for reference | VERY LOW |
| `ocr_eval_debug.py` | `scripts/archives/phase3_debug/ocr_eval_debug.py` | Temporary debug; archive for reference | VERY LOW |
| `vector_store_backup_20261208_150730/` | `backups/vector_store_backup_20261208_150730/` | Organized backups folder | MEDIUM: Keep on disk for 2 weeks as rollback insurance; delete after confidence grows |
| `vector_store_ocr_eval/` | DELETE or move to `backups/archive/` | Phase 2 evaluation database; superseded by production re-index | LOW: Can delete if disk space needed; backup first if replicating Phase 2 results needed |

---

## GITHUB `.gitignore` REQUIREMENTS

Ensure these patterns are in `.gitignore`:

```
# Environment & secrets
.env
.env.*
!.env.example

# Virtual environment
.venv/
*.egg-info/

# Build & cache
.pytest_cache/
__pycache__/
*.pyc
*.pyo

# Vector stores (do NOT commit)
vector_store/
vector_store_*/
backups/

# OS/IDE
.DS_Store
.idea/
*.swp
```

---

## SUMMARY

âœ… **Source (src/, tests/):** Fully ready for GitHub. Use relative paths; no secrets.

âœ… **Scripts:** Relocate to `scripts/` subfolder to separate transient evaluation work from core code.

âœ… **Data:** Decide separately: include small samples or link to external source.

âŒ **Vector stores, .env files, backups:** Never commit. Already excluded by `.gitignore`.

âŒ **Notebooks, debug scripts:** Archive or delete after review.
