"""Resolve RAUL_MI repository root (portable)."""
from pathlib import Path

RAUL_MI_ROOT = Path(__file__).resolve().parent
