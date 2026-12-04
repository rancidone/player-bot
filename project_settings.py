"""Paths in the local source checkout."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
JOBS_FILE = ROOT / ".jobs.sqlite3"
