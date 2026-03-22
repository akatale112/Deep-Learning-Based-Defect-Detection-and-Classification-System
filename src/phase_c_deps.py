"""
Shared Phase C dependency checks (Ultralytics / Python version hints).
"""

from __future__ import print_function

import sys


def ultralytics_import_error_message(exc):
    # type: (Exception) -> str
    """Human-readable hint when ultralytics is missing or pip has no wheel."""
    ver = sys.version_info
    lines = [
        "Ultralytics import failed: %s" % exc,
        "",
        "Your Python: %d.%d.%d" % (ver.major, ver.minor, ver.micro),
    ]
    if ver < (3, 8):
        lines.extend(
            [
                "",
                "Ultralytics requires Python 3.8 or newer.",
                "Create a fresh venv with python3.10+ or module load python/3.10 on the cluster, then:",
                "  pip install -U pip",
                "  pip install -r requirements-phase-c.txt",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "If `pip install ultralytics` shows 'No matching distribution found':",
                "  python3 -m pip install -U pip setuptools wheel",
                "  pip install ultralytics",
                "",
                "Or install the full Phase C stack:",
                "  pip install -r requirements-phase-c.txt",
            ]
        )
    return "\n".join(lines)
