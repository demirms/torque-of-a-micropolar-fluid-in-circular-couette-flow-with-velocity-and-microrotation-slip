"""Folder layout of the repository.

Every script is run from the repository root (``python scripts/<script>.py``) and uses these
paths; nothing depends on the current working directory or on absolute paths.

    data/      CSV data written and read by the scripts (figure data, tables)
    figures/   figure files (PDF vector graphics and 600 dpi PNG)
    outputs/   recorded console output of every script (``<script>.txt``)
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
DATA_DIR = REPO_ROOT / "data"
FIGURE_DIR = REPO_ROOT / "figures"
OUTPUT_DIR = REPO_ROOT / "outputs"

for _d in (DATA_DIR, FIGURE_DIR, OUTPUT_DIR):
    _d.mkdir(exist_ok=True)
