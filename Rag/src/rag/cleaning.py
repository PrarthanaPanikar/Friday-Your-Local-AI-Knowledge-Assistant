"""Stage B â€” text cleaning.

Takes raw text extracted by Stage A (ingestion) and returns clean text
suitable for chunking.

What this module does
---------------------
* Normalises line endings to ``\\n``.
* Collapses runs of blank lines to at most two (preserving paragraph breaks).
* Removes trailing whitespace from every line.
* Strips leading / trailing whitespace from the whole document.
* Leaves intentional double-newline paragraph breaks intact so Stage C can
  still split on ``\\n\\n``.

What it deliberately does NOT do
---------------------------------
* It does not remove hyphens, numbers, or punctuation â€” these appear inside
  technical content (formulae, citations, identifiers).
* It does not lower-case or stem text â€” that is the embeddings model's job.
* It does not alter PDF page-break artefacts beyond whitespace normalisation.
  Aggressive header/footer stripping is out of scope for this stage.

The public API is a single function ``clean_text(text) -> str`` and a thin
wrapper ``clean_document(doc) -> Document`` that works on LangChain Document
objects without mutating the original.
"""

from __future__ import annotations

import re
from copy import deepcopy

from langchain_core.documents import Document

# Matches three or more consecutive newlines (after line-ending normalisation).
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")

# Matches whitespace-only characters at the end of a line (before \n or end).
_TRAILING_WHITESPACE = re.compile(r"[ \t]+$", re.MULTILINE)

# Matches runs of spaces / tabs inside a line that exceed a single space â€”
# only applied *within* lines, not across newlines, to preserve indentation
# intent in code snippets.  We collapse but keep at least one space.
_INLINE_WHITESPACE = re.compile(r"[ \t]{2,}")


def clean_text(text: str) -> str:
    """Return a normalised copy of *text*.

    Steps applied in order:

    1. Normalise Windows / old-Mac line endings to Unix ``\\n``.
    2. Remove trailing whitespace from every line.
    3. Collapse runs of three or more blank lines to exactly two ``\\n``
       (one blank line between paragraphs).
    4. Collapse runs of inline whitespace (spaces / tabs) within a line
       to a single space.
    5. Strip leading and trailing whitespace from the whole document.
    """
    if not text:
        return text

    # 1. Normalise line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Remove trailing whitespace from each line.
    text = _TRAILING_WHITESPACE.sub("", text)

    # 3. Collapse excess blank lines (keep at most one blank line = two \n).
    text = _EXCESS_BLANK_LINES.sub("\n\n", text)

    # 4. Collapse inline whitespace runs within lines.
    text = _INLINE_WHITESPACE.sub(" ", text)

    # 5. Strip surrounding whitespace.
    return text.strip()


def clean_document(doc: Document) -> Document:
    """Return a new Document with cleaned ``page_content``.

    The original Document is not mutated.  All metadata is preserved exactly.
    Returns the same Document (by identity) when ``page_content`` is already
    clean (i.e. ``clean_text`` produced an identical string).
    """
    cleaned = clean_text(doc.page_content)
    if cleaned == doc.page_content:
        return doc
    new_doc = deepcopy(doc)
    new_doc.page_content = cleaned
    return new_doc


def clean_documents(docs: list[Document]) -> list[Document]:
    """Apply ``clean_document`` to every document in *docs*.

    Documents that become empty after cleaning are dropped from the output.
    """
    result: list[Document] = []
    for doc in docs:
        cleaned = clean_document(doc)
        if cleaned.page_content:
            result.append(cleaned)
    return result
