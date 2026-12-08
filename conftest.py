"""pytest configuration — adds project root to sys.path."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECTS = ROOT.parents[1]

# Ensure both the project root (src/) and projects/ (shared/) are importable
for p in (str(ROOT), str(PROJECTS)):
    if p not in sys.path:
        sys.path.insert(0, p)
