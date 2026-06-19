"""Per-KC Bayesian Knowledge Tracing (Corbett & Anderson 1995).

Exact update equations (no LLM, fully deterministic):

    p_correct(p, params) = p*(1-slip) + (1-p)*guess

    posterior | correct:   num = p*(1-slip);  den = p*(1-slip)+(1-p)*guess
    posterior | incorrect: num = p*slip;       den = p*slip+(1-p)*(1-guess)
    p_cond = num/den

    learn step:  p_next = p_cond + (1 - p_cond) * p_learn

``update_bkt`` returns a NEW ``BKTState`` (the input is not mutated) plus a small
telemetry dict the engine threads into the event log / Attempt fields.
"""
from __future__ import annotations

from typing import Dict, Tuple

from app.contracts import MASTERY_THRESHOLD, BKTParams, BKTState


def p_correct(p_mastery: float, params: BKTParams) -> float:
    """Predicted probability of a correct response given current mastery."""
    return p_mastery * (1.0 - params.p_slip) + (1.0 - p_mastery) * params.p_guess


def posterior(p_mastery: float, params: BKTParams, correct: bool) -> float:
    """Bayesian posterior P(mastered | observation), BEFORE the learn step."""
    if correct:
        num = p_mastery * (1.0 - params.p_slip)
        den = p_mastery * (1.0 - params.p_slip) + (1.0 - p_mastery) * params.p_guess
    else:
        num = p_mastery * params.p_slip
        den = p_mastery * params.p_slip + (1.0 - p_mastery) * (1.0 - params.p_guess)
    if den == 0.0:
        # Degenerate guard (only with extreme params); fall back to the prior.
        return p_mastery
    return num / den


def _learn_step(p_cond: float, params: BKTParams) -> float:
    return p_cond + (1.0 - p_cond) * params.p_learn


def update_bkt(state: BKTState, correct: bool) -> Tuple[BKTState, Dict[str, float]]:
    """Apply one BKT opportunity. Returns (new_state, telemetry).

    telemetry keys: pre_mastery, post_mastery, was_slip, p_correct_pred.
    - was_slip is True only when the KC was already mastered (pre >= threshold)
      and the learner got it wrong.
    - consecutive_unmastered increments while the KC is NOT mastered post-update,
      and resets to 0 once it is mastered.
    """
    params = state.params
    pre = state.p_mastery
    pred = p_correct(pre, params)

    p_cond = posterior(pre, params, correct)
    p_next = _learn_step(p_cond, params)
    # numerical clamp
    if p_next < 0.0:
        p_next = 0.0
    elif p_next > 1.0:
        p_next = 1.0

    was_slip = (pre >= MASTERY_THRESHOLD) and (not correct)
    mastered_now = p_next >= MASTERY_THRESHOLD
    consecutive = 0 if mastered_now else state.consecutive_unmastered + 1

    new_state = BKTState(
        kc_id=state.kc_id,
        params=params,
        p_mastery=p_next,
        opportunities=state.opportunities + 1,
        consecutive_unmastered=consecutive,
    )
    telemetry = {
        "pre_mastery": pre,
        "post_mastery": p_next,
        "was_slip": was_slip,
        "p_correct_pred": pred,
    }
    return new_state, telemetry
