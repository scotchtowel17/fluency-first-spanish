"""Workstream F — evaluation & Goodhart harness (cross-cutting).

North star = DELAYED / TRANSFER learning gain (EI, C-test, fluency deltas), NEVER
engagement (adaptive-layer D; methodology 0.5). This package replays the immutable
EventLog into north-star metrics, runs deterministic A/B tests with a Goodhart guard,
exposes the failure-mode detectors, and provides an ABROCA fairness stub.
"""
from __future__ import annotations

from .detectors import (
    GAMING_MIN_PLAUSIBLE_LATENCY_MS,
    carelessness,
    divergence,
    gaming,
    make_flag_event,
    wheel_spinning,
)
from .fairness import abroca
from .harness import ABTest, DEFAULT_GAIN_MARGIN, replay

__all__ = [
    # harness
    "replay",
    "ABTest",
    "DEFAULT_GAIN_MARGIN",
    # detectors
    "wheel_spinning",
    "gaming",
    "carelessness",
    "divergence",
    "make_flag_event",
    "GAMING_MIN_PLAUSIBLE_LATENCY_MS",
    # fairness
    "abroca",
]
