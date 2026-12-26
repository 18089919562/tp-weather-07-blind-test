"""TP-Weather 0.7 standalone rigorous evaluation package (pure CPU, read-only legacy reuse)."""

from __future__ import annotations

import os
import sys

# Defense-in-depth against accidental __pycache__ creation inside read-only legacy directories.
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

__version__ = "0.1.0"
__all__ = ["__version__"]
