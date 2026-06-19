"""Shared test fixtures and import-path setup.

Ensures the repo root is importable (so `import app...` works) regardless of the
pytest invocation directory, and provides the curriculum/items as fixtures.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.data import build_curriculum  # noqa: E402


# A fixed clock for deterministic FSRS/time-based tests (no wall-clock reads).
FIXED_NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def now():
    return FIXED_NOW


@pytest.fixture
def curriculum_and_items():
    return build_curriculum()


@pytest.fixture
def curriculum(curriculum_and_items):
    return curriculum_and_items[0]


@pytest.fixture
def items(curriculum_and_items):
    return curriculum_and_items[1]
