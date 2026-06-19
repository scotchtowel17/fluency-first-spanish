"""FSRS card schema and default parameters (methodology 2.1; adaptive-layer A).

FSRS (Ye / Anki default since v23.10) models Difficulty, Stability, Retrievability.
The methodology pins FSRS as the scheduling engine at a high retention target
(~90%). The *algorithm* lives in app/engine/fsrs.py; this module is the data
contract: the card state and the parameter vector. All scheduling functions take
an explicit `now` so behaviour is deterministic and testable.
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from .enums import FSRSState

# FSRS-5 default parameters (19 weights). These are the published defaults; the
# methodology's epistemic note applies — treat as a starting point, re-fit on data.
FSRS5_DEFAULT_WEIGHTS: List[float] = [
    0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046, 1.54575,
    0.1192, 1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315, 2.9898, 0.51655, 0.6621,
]

# Decay constant for the power-law forgetting curve R(t) = (1 + FACTOR * t/S)^DECAY.
FSRS_DECAY: float = -0.5
FSRS_FACTOR: float = 19.0 / 81.0  # = 0.9 ** (1/DECAY) - 1, so R(S)=0.9 at t=S


class FSRSParameters(BaseModel):
    """Tunable FSRS configuration."""

    weights: List[float] = Field(default_factory=lambda: list(FSRS5_DEFAULT_WEIGHTS))
    request_retention: float = Field(0.90, gt=0.0, lt=1.0, description="target retention (~90%, methodology 2.1)")
    maximum_interval_days: int = Field(365 * 5, ge=1)

    def model_post_init(self, _ctx) -> None:  # noqa: D401
        if len(self.weights) != 19:
            raise ValueError("FSRS-5 requires exactly 19 weights")


class FSRSCard(BaseModel):
    """Per-KC spaced-repetition state.

    `due`/`last_review` are stored as datetimes. Retrievability is not stored (it
    is a function of elapsed time and stability); compute it via the engine.
    """

    kc_id: str
    state: FSRSState = FSRSState.NEW
    stability: float = Field(0.0, ge=0.0, description="S: days until R decays to request_retention")
    difficulty: float = Field(0.0, ge=0.0, le=10.0, description="D in [1,10]; 0 only before first review")
    due: Optional[datetime] = None
    last_review: Optional[datetime] = None
    reps: int = 0
    lapses: int = 0
    elapsed_days: float = 0.0
    scheduled_days: float = 0.0

    def is_due(self, now: datetime) -> bool:
        """Reviews are due at/after `due`; NEW cards are always available."""
        if self.state == FSRSState.NEW or self.due is None:
            return True
        return now >= self.due
