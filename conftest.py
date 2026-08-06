"""Anchor the repo root on sys.path.

Entry points (evals/<name>/task.py, analysis/*.py, core/ scripts) each insert the
root themselves via a small bootstrap header, so they run under `python <file>` and
`inspect eval <file>`. This conftest covers the remaining case — `pytest` collecting
from anywhere in the tree — so `from core import ...` resolves there too.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
