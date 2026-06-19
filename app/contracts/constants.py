"""Spec-pinned constants shared across workstreams.

Each value here is a hard requirement quoted from the goal / specs. Changing one
is a deviation that must be justified in writing (SPEC_TRACE.md).
"""
from __future__ import annotations

# Mastery: declare a KC mastered at P(mastery) >= 0.95 (adaptive-layer A/B; Cognitive Tutor).
MASTERY_THRESHOLD: float = 0.95

# Desirable-difficulty band for NEW material (Wilson et al. 2019 '85% Rule';
# adaptive-layer B). A setpoint, not a law — tunable. We hold rolling success here.
TARGET_SUCCESS_RATE: float = 0.85
SUCCESS_BAND_LOW: float = 0.70   # < 0.70 => frustration (retune easier)
SUCCESS_BAND_HIGH: float = 0.95  # > 0.95 => boredom (retune harder)

# Wheel-spinning: intervene if a KC is unmastered after this many opportunities
# (Beck & Gong; adaptive-layer C says intervene by ~8-10).
WHEEL_SPIN_THRESHOLD: int = 9

# FSRS target retention (~90%, methodology 2.1).
FSRS_REQUEST_RETENTION: float = 0.90

# BKT degeneracy guards (Corbett & Anderson; pinned by the goal).
BKT_MAX_GUESS: float = 0.30   # P(G) < 0.30
BKT_MAX_SLIP: float = 0.10    # P(S) < 0.10

# Comprehensible-input comprehension sweet spot (methodology 1.1 / 7.3).
COVERAGE_MIN: float = 0.95
COVERAGE_MAX: float = 0.98

# FSI honest roadmap anchors, in learning hours (methodology 3.1) — used by the
# dashboard. Presented as aptitude/input-quality dependent, never as promises.
FSI_MILESTONES_HOURS = {
    "sustain_simple_conversations": 150,
    "comfortable_everyday_fluency": 300,
    "professional_proficiency": 600,
}

# Davies oral-coverage anchor points (cumulative % of speech by top-N lemmas, 2.4).
DAVIES_ORAL_COVERAGE = {250: 0.65, 750: 0.82, 1000: 0.878, 2000: 0.927, 3000: 0.940}

# Goodhart divergence flag (0.5): speed up while accuracy falls => not progress.
DIVERGENCE_SPEED_RISE: float = 0.10   # +10% articulation rate ...
DIVERGENCE_ACCURACY_DROP: float = 0.05  # ... with >=5% accuracy drop => flag
