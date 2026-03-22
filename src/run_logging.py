"""
Shared logging + optional tqdm wrappers for CLI scripts (Phase A / Phase B / later).

Python 3.6+.
"""

from __future__ import print_function

import logging
import sys
from pathlib import Path
from typing import Any, Optional


class _FlushStreamHandler(logging.StreamHandler):
    """Flush after every record so lines appear immediately in pipes / Slurm PTYs."""

    def emit(self, record):
        super(_FlushStreamHandler, self).emit(record)
        try:
            self.flush()
        except Exception:
            pass


class _FlushFileHandler(logging.FileHandler):
    def emit(self, record):
        super(_FlushFileHandler, self).emit(record)
        try:
            self.flush()
        except Exception:
            pass


def configure_logger(name, log_file, level_name, console=True):
    # type: (str, Optional[Path], str, bool) -> logging.Logger
    """Attach stream and optional file handlers to a dedicated logger (does not touch root)."""
    level = getattr(logging, str(level_name).upper(), logging.INFO)
    if not isinstance(level, int):
        level = logging.INFO
    log = logging.getLogger(name)
    log.handlers = []
    log.setLevel(level)
    log.propagate = False
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if console:
        ch = _FlushStreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(fmt)
        log.addHandler(ch)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = _FlushFileHandler(str(log_file), encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def tqdm_iter(iterable, disable=False, **kwargs):
    # type: (Any, bool, Any) -> Any
    """Wrap iterable with tqdm when available; otherwise pass through."""
    if disable:
        return iterable
    try:
        from tqdm import tqdm  # type: ignore
    except ImportError:
        return iterable
    # Log lines often go to stdout; keep bars on stderr and refresh often (Slurm / srun).
    if "file" not in kwargs:
        kwargs["file"] = sys.stderr
    kwargs.setdefault("mininterval", 0.5)
    kwargs.setdefault("dynamic_ncols", True)
    return tqdm(iterable, **kwargs)
