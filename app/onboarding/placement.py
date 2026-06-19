"""Adaptive placement: EI + C-test (methodology 0.3).

Lightweight validated proxies place the learner: elicited imitation (correlates
with global oral proficiency) and a C-test (reading/grammar/range). Scoring is
deterministic token-overlap (no NLU in this slice). Results seed the Elo ability
estimate (cold-start) and a coarse CEFR estimate — measured, not self-reported,
and never the sole gate on progress (0.5).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Tuple

from app.contracts import CEFRLevel, Item, ItemType, PlacementResult
from app.engine import estimate_ability_from_responses

# CEFR -> Elo difficulty (400-point logit scale used by the engine). Centred on B1.
_CEFR_DIFFICULTY = {
    CEFRLevel.A1: -200.0, CEFRLevel.A2: -100.0, CEFRLevel.B1: 0.0,
    CEFRLevel.B2: 100.0, CEFRLevel.C1: 200.0, CEFRLevel.C2: 300.0,
}


def cefr_to_difficulty(cefr: CEFRLevel) -> float:
    return _CEFR_DIFFICULTY.get(cefr, 0.0)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", " ", s)


def _tokens(s: str) -> List[str]:
    return [t for t in _norm(s).split() if t]


def placement_battery(items: Dict[str, Item]) -> List[Item]:
    """The ordered placement items: EI then C-test, easiest first."""
    battery = [it for it in items.values()
               if it.item_type in (ItemType.ELICITED_IMITATION, ItemType.C_TEST)]
    return sorted(battery, key=lambda it: (it.item_type.value, it.cefr_level.ordinal, it.id))


def score_placement_item(item: Item, response: str) -> Tuple[float, bool]:
    """Token-overlap score in [0,1] of the response against the expected target.

    EI: fraction of expected sentence tokens reproduced. C-test: fraction of the
    restored words present. correct := score >= 0.6.
    """
    resp_tokens = set(_tokens(response))
    if not item.expected:
        return (0.0, False)
    if item.item_type == ItemType.C_TEST:
        targets = [_norm(w) for w in item.expected]
        hits = sum(1 for w in targets if w in resp_tokens)
        score = hits / len(targets) if targets else 0.0
    else:  # EI: compare to the (single) expected sentence
        exp_tokens = _tokens(item.expected[0])
        if not exp_tokens:
            return (0.0, False)
        hits = sum(1 for t in exp_tokens if t in resp_tokens)
        score = hits / len(exp_tokens)
    return (round(score, 4), score >= 0.6)


def estimate_cefr(ei_score: float, c_test_score: float) -> CEFRLevel:
    combined = 0.5 * ei_score + 0.5 * c_test_score
    for level, ceiling in [
        (CEFRLevel.A1, 0.25), (CEFRLevel.A2, 0.45), (CEFRLevel.B1, 0.65),
        (CEFRLevel.B2, 0.80), (CEFRLevel.C1, 0.92),
    ]:
        if combined < ceiling:
            return level
    return CEFRLevel.C2


def finalize_placement(records: List[dict]) -> PlacementResult:
    """records: [{item_type, cefr, score, correct}]. Returns the PlacementResult.

    initial_ability comes from sequential Elo over (difficulty, correct) pairs
    (cold-start joint estimation); ei/c_test scores are the mean per instrument.
    """
    ei = [r["score"] for r in records if r["item_type"] == ItemType.ELICITED_IMITATION.value]
    ct = [r["score"] for r in records if r["item_type"] == ItemType.C_TEST.value]
    ei_score = sum(ei) / len(ei) if ei else 0.0
    c_test_score = sum(ct) / len(ct) if ct else 0.0
    responses: List[Tuple[float, bool]] = [(r["difficulty"], r["correct"]) for r in records]
    ability = estimate_ability_from_responses(responses) if responses else 0.0
    return PlacementResult(
        ei_score=round(ei_score, 4),
        c_test_score=round(c_test_score, 4),
        estimated_cefr=estimate_cefr(ei_score, c_test_score),
        initial_ability=round(ability, 2),
    )
