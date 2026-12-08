"""Small helpers shared by several pipeline stages."""

from __future__ import annotations

import logging
from pathlib import Path, PurePath


def relative_posix_path(path: str | PurePath, root: str | PurePath) -> str:
    """Return ``path`` relative to ``root`` using forward slashes.

    Notebook output showed ``source`` metadata such as ``..\\data\\text_files\\x.txt``:
    it depended on the working directory and on the operating system. A stable
    source string is essential for duplicate detection, so we always store
    ``data/text_files/x.txt`` style paths.

    If ``path`` is not inside ``root`` the file name alone is returned, so that an
    absolute path from someone's machine never ends up in stored metadata.
    """
    path_str = str(path)
    root_str = str(root)
    # Treat Windows-style strings correctly even when running on Linux/macOS.
    if "\\" in path_str or "\\" in root_str:
        from pathlib import PureWindowsPath

        p, r = PureWindowsPath(path_str), PureWindowsPath(root_str)
    else:
        p, r = Path(path_str), Path(root_str)
    try:
        return p.relative_to(r).as_posix()
    except ValueError:
        return p.name


def setup_logging(level: int | str = logging.INFO) -> None:
    """Configure console logging once (safe to call repeatedly)."""
    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
