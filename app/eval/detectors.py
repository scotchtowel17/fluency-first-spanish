"""Goodhart / failure-mode detectors (Workstream F).

Each detector is a PURE function of its inputs (no clock, no randomness) and
returns either a bool or a structured flag dict. They encode the adaptive-layer C
and methodology-0.5 safeguards that keep us honest about *learning*, not proxies:

  * wheel_spinning  — many opportunities, still unmastered (Beck & Gong).
  * gaming          — implausibly fast AND wrong (button-mashing / system-gaming).
  * carelessness    — a miss on an already-mastered KC (a "slip", adaptive-layer C).
  * divergence      — speaking faster while getting *less* accurate. Speed rising
                      with accuracy falling is NOT progress (methodology 0.5).

`make_flag_event(...)` packages any detector finding into a contract `Event` so it
can be appended to the immutable `EventLog` the harness later replays.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from app.contracts import (
    Attempt,
    BKTState,
    DIVERGENCE_ACCURACY_DROP,
    DIVERGENCE_SPEED_RISE,
    Event,
    EventType,
    WHEEL_SPIN_THRESHOLD,
)

# --- gaming heuristic threshold -------------------------------------------------
# A response that arrives faster than this AND is wrong is treated as gaming the
# system (a human reading the prompt, parsing meaning, and producing L2 cannot
# plausibly do so this quickly). Documented, tunable Stage-1 heuristic.
GAMING_MIN_PLAUSIBLE_LATENCY_MS: int = 800


def wheel_spinning(
    bkt_state_or_attempts: Union[BKTState, List[Attempt]],
    threshold: int = WHEEL_SPIN_THRESHOLD,
) -> bool:
    """True when a KC remains unmastered after >= ``threshold`` opportunities.

    Accepts either a ``BKTState`` (uses ``consecutive_unmastered`` / ``opportunities``
    and ``mastered``) or a list of ``Attempt`` for a single KC (counts attempts).
    """
    if isinstance(bkt_state_or_attempts, BKTState):
        st = bkt_state_or_attempts
        if st.mastered:
            return False
        # Prefer the consecutive-unmastered counter; fall back to total opportunities.
        count = max(st.consecutive_unmastered, st.opportunities)
        return count >= threshold

    attempts = list(bkt_state_or_attempts)
    # If the post-mastery on the latest attempt shows mastery, not spinning.
    if attempts:
        last = attempts[-1]
        if last.post_mastery is not None and last.post_mastery >= 0.95:
            return False
    return len(attempts) >= threshold


def gaming(
    attempts: List[Attempt],
    min_plausible_latency_ms: int = GAMING_MIN_PLAUSIBLE_LATENCY_MS,
) -> bool:
    """Flag when ANY response is implausibly fast AND wrong.

    Heuristic: a wrong answer returned in under ``min_plausible_latency_ms`` (default
    800 ms) is not a genuine retrieval attempt — it is button-mashing / gaming. We
    require both conditions (fast *and* wrong) so that fast *correct* answers
    (genuine fluency) are never penalised.
    """
    for a in attempts:
        if a.correct:
            continue
        if a.latency_ms is not None and a.latency_ms < min_plausible_latency_ms:
            return True
    return False


def carelessness(attempts: List[Attempt]) -> bool:
    """Flag a careless slip: a miss on an already-mastered KC.

    Uses the attempt's ``was_slip`` flag when the engine set it; otherwise infers a
    slip from ``pre_mastery >= 0.95`` with an incorrect response.
    """
    for a in attempts:
        if a.correct:
            continue
        if a.was_slip:
            return True
        if a.pre_mastery is not None and a.pre_mastery >= 0.95:
            return True
    return False


def divergence(
    articulation_rate_history: List[float],
    accuracy_history: List[float],
    speed_rise: float = DIVERGENCE_SPEED_RISE,
    accuracy_drop: float = DIVERGENCE_ACCURACY_DROP,
) -> bool:
    """True when articulation rate ROSE while accuracy FELL — the Goodhart trap.

    Compares first vs last observation in each history. Returns True only when the
    relative speed rise is >= ``speed_rise`` (default +10%) AND the absolute accuracy
    drop is >= ``accuracy_drop`` (default 5 points). Speeding up while getting less
    accurate is NOT progress (methodology 0.5).
    """
    if len(articulation_rate_history) < 2 or len(accuracy_history) < 2:
        return False

    speed_start = articulation_rate_history[0]
    speed_end = articulation_rate_history[-1]
    acc_start = accuracy_history[0]
    acc_end = accuracy_history[-1]

    if speed_start <= 0:
        return False

    rel_speed_rise = (speed_end - speed_start) / speed_start
    abs_acc_drop = acc_start - acc_end

    return rel_speed_rise >= speed_rise and abs_acc_drop >= accuracy_drop


# --- flag packaging -------------------------------------------------------------

_FLAG_EVENT_TYPES: Dict[str, EventType] = {
    "wheel_spinning": EventType.WHEEL_SPIN_FLAG,
    "gaming": EventType.GAMING_FLAG,
    "carelessness": EventType.CARELESS_FLAG,
    "careless": EventType.CARELESS_FLAG,
    "divergence": EventType.DIVERGENCE_FLAG,
    "slip": EventType.SLIP_DETECTED,
}


def make_flag_event(
    detector: str,
    learner_id: str,
    timestamp: datetime,
    payload: Optional[Dict[str, Any]] = None,
) -> Event:
    """Package a detector finding into a contract ``Event`` for the EventLog.

    ``detector`` is one of: wheel_spinning, gaming, carelessness, divergence, slip.
    """
    try:
        event_type = _FLAG_EVENT_TYPES[detector]
    except KeyError as exc:  # pragma: no cover - guards programmer error
        raise ValueError(
            f"unknown detector {detector!r}; expected one of {sorted(_FLAG_EVENT_TYPES)}"
        ) from exc
    body: Dict[str, Any] = {"detector": detector}
    if payload:
        body.update(payload)
    return Event(
        type=event_type,
        learner_id=learner_id,
        timestamp=timestamp,
        payload=body,
    )
