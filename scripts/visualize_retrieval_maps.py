"""Alias wrapper around gazelle_semantic_retrieval/visualize.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).resolve().parents[1] / "visualize.py"), *sys.argv[1:]]))

