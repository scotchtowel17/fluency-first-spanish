"""FSRS-5 scheduler (free spaced-repetition scheduler, v5).

Implements the published FSRS-5 formulas exactly, using the contract's
``FSRS5_DEFAULT_WEIGHTS`` (w[0..18]), ``FSRS_DECAY = -0.5`` and
``FSRS_FACTOR = 19/81``. All functions take an explicit ``now`` so behaviour is
deterministic and testable.

Weight roles (FSRS-5):
    w[0..3] : initial stability per first grade (Again/Hard/Good/Easy)
    w[4],w[5]: initial difficulty
    w[6]    : difficulty change slope
    w[7]    : difficulty mean-reversion toward init_difficulty(EASY)
    w[8..10]: stability-increase (success) terms
    w[11..14]: post-lapse stability
    w[15]   : hard-grade penalty multiplier on success
    w[16]   : easy-grade bonus multiplier on success
    w[17],w[18]: (short-term same-day) terms — not used in this day-granularity slice
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Optional

from app.contracts import (
    FSRS5_DEFAULT_WEIGHTS,
    FSRS_DECAY,
    FSRS_FACTOR,
    FSRSCard,
    FSRSParameters,
    FSRSState,
    Rating,
)

_DEFAULT_PARAMS = FSRSParameters()


def _clamp_difficulty(d: float) -> float:
    return min(10.0, max(1.0, d))


def retrievability(elapsed_days: float, stability: float) -> float:
    """R(t,S) = (1 + FACTOR * t/S) ** DECAY. By construction R(S,S) = 0.9."""
    if stability <= 0.0:
        return 0.0
    return (1.0 + FSRS_FACTOR * elapsed_days / stability) ** FSRS_DECAY


def next_interval(stability: float, request_retention: float, maximum_interval_days: int = 365 * 5) -> int:
    """Invert R to the interval that lands at ``request_retention``.

        I = (S / FACTOR) * (r ** (1/DECAY) - 1)

    Clamped to [1, maximum_interval_days] and rounded. With r=0.9 this returns ~S.
    """
    interval = (stability / FSRS_FACTOR) * (request_retention ** (1.0 / FSRS_DECAY) - 1.0)
    interval = round(interval)
    if interval < 1:
        interval = 1
    if interval > maximum_interval_days:
        interval = maximum_interval_days
    return int(interval)


def init_difficulty(grade: int, weights=FSRS5_DEFAULT_WEIGHTS) -> float:
    """D0(G) = w[4] - exp(w[5]*(G-1)) + 1, clamped to [1,10]."""
    d0 = weights[4] - math.exp(weights[5] * (grade - 1)) + 1.0
    return _clamp_difficulty(d0)


def init_stability(grade: int, weights=FSRS5_DEFAULT_WEIGHTS) -> float:
    """S0(G) = w[G-1] for G in 1..4."""
    return weights[grade - 1]


def next_difficulty(difficulty: float, grade: int, weights=FSRS5_DEFAULT_WEIGHTS) -> float:
    """D' with linear-damped update and mean reversion toward init_difficulty(EASY=4)."""
    delta_d = -weights[6] * (grade - 3)
    dp = difficulty + delta_d * (10.0 - difficulty) / 9.0
    d_double = weights[7] * init_difficulty(4, weights) + (1.0 - weights[7]) * dp
    return _clamp_difficulty(d_double)


def next_stability_success(
    difficulty: float, stability: float, retr: float, grade: int, weights=FSRS5_DEFAULT_WEIGHTS
) -> float:
    """Stability after a successful review (G >= 2)."""
    s_inc = (
        math.exp(weights[8])
        * (11.0 - difficulty)
        * (stability ** (-weights[9]))
        * (math.exp(weights[10] * (1.0 - retr)) - 1.0)
    )
    if grade == Rating.HARD.value:
        s_inc *= weights[15]
    if grade == Rating.EASY.value:
        s_inc *= weights[16]
    return stability * (1.0 + s_inc)


def next_stability_lapse(
    difficulty: float, stability: float, retr: float, weights=FSRS5_DEFAULT_WEIGHTS
) -> float:
    """Post-lapse stability (G == 1). Never exceeds the pre-lapse stability."""
    s_lapse = (
        weights[11]
        * (difficulty ** (-weights[12]))
        * (((stability + 1.0) ** weights[13]) - 1.0)
        * math.exp(weights[14] * (1.0 - retr))
    )
    return min(s_lapse, stability)


def review(
    card: FSRSCard,
    rating: Rating,
    now: datetime,
    params: FSRSParameters = _DEFAULT_PARAMS,
) -> FSRSCard:
    """Schedule the next review. Returns an updated copy (input not mutated)."""
    weights = params.weights
    grade = rating.value

    if card.state == FSRSState.NEW or card.last_review is None:
        stability = init_stability(grade, weights)
        difficulty = init_difficulty(grade, weights)
        elapsed = 0.0
        lapses = card.lapses + (1 if rating == Rating.AGAIN else 0)
        new_state = FSRSState.REVIEW if rating != Rating.AGAIN else FSRSState.LEARNING
    else:
        elapsed = max(0.0, (now - card.last_review).total_seconds() / 86400.0)
        retr = retrievability(elapsed, card.stability)
        difficulty = next_difficulty(card.difficulty, grade, weights)
        if rating == Rating.AGAIN:
            stability = next_stability_lapse(difficulty, card.stability, retr, weights)
            lapses = card.lapses + 1
            new_state = FSRSState.RELEARNING
        else:
            stability = next_stability_success(difficulty, card.stability, retr, grade, weights)
            lapses = card.lapses
            new_state = FSRSState.REVIEW

    stability = max(stability, 0.01)
    difficulty = _clamp_difficulty(difficulty)
    scheduled = next_interval(stability, params.request_retention, params.maximum_interval_days)
    due = now + timedelta(days=scheduled)

    return FSRSCard(
        kc_id=card.kc_id,
        state=new_state,
        stability=stability,
        difficulty=difficulty,
        due=due,
        last_review=now,
        reps=card.reps + 1,
        lapses=lapses,
        elapsed_days=elapsed,
        scheduled_days=float(scheduled),
    )


def rating_from_outcome(
    correct: bool,
    latency_ms: Optional[int] = None,
    time_limit_s: Optional[int] = None,
) -> Rating:
    """Map a scored outcome to an FSRS rating.

    Thresholds (documented):
      - Wrong            -> AGAIN.
      - Correct, no timing info -> GOOD (neutral default).
      - Correct & there is a time limit:
          * used <= 60% of the limit (fast/automatized) -> EASY
          * used >= 90% of the limit (slow, near/over)   -> HARD
          * otherwise (comfortable middle)               -> GOOD
    """
    if not correct:
        return Rating.AGAIN
    if latency_ms is None or time_limit_s is None or time_limit_s <= 0:
        return Rating.GOOD
    used_fraction = (latency_ms / 1000.0) / time_limit_s
    if used_fraction <= 0.60:
        return Rating.EASY
    if used_fraction >= 0.90:
        return Rating.HARD
    return Rating.GOOD
