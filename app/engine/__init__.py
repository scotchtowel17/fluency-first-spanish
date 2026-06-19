"""Workstream B — the adaptive engine (Elo, BKT, FSRS, sequencing policy, sim).

Public API. Everything here is deterministic given its inputs; randomness exists
only inside ``simulation`` (seeded explicitly).
"""
from __future__ import annotations

from app.engine.bkt import p_correct, posterior, update_bkt
from app.engine.elo import (
    ELO_SCALE,
    estimate_ability_from_responses,
    expected_score,
    uncertainty_k,
    update_pair,
)
from app.engine.fsrs import (
    init_difficulty,
    init_stability,
    next_difficulty,
    next_interval,
    next_stability_lapse,
    next_stability_success,
    rating_from_outcome,
    retrievability,
    review,
)
from app.engine.policy import (
    DIFFICULTY_STEP_CAP,
    Decision,
    SequencingPolicy,
    predicted_success,
    update_after_attempt,
)
from app.engine.simulation import SyntheticLearner, run_simulation

__all__ = [
    # elo
    "expected_score", "update_pair", "estimate_ability_from_responses",
    "uncertainty_k", "ELO_SCALE",
    # bkt
    "p_correct", "posterior", "update_bkt",
    # fsrs
    "retrievability", "next_interval", "init_difficulty", "init_stability",
    "next_difficulty", "next_stability_success", "next_stability_lapse",
    "review", "rating_from_outcome",
    # policy
    "SequencingPolicy", "Decision", "update_after_attempt", "predicted_success",
    "DIFFICULTY_STEP_CAP",
    # simulation
    "SyntheticLearner", "run_simulation",
]
