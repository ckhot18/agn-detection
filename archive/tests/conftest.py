"""Make the archive scripts and current src package importable for archived tests."""
from pathlib import Path
import sys

ARCHIVE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ARCHIVE_ROOT.parent
for path in (REPO_ROOT / "src", ARCHIVE_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
