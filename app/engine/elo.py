"""Elo joint ability/difficulty estimator (Pelánek 2016; adaptive-layer A cold-start).

We use the standard chess-style logistic with a 400-point scale so that item
difficulties live on the SAME numeric scale as ``Item.elo_difficulty`` (a float,
typically seeded near 0 and ranging roughly +/- a few hundred). All functions are
pure: no wall-clock, no RNG.

Conventions
-----------
- ``expected_score(ability, difficulty)`` = P(correct) under the logistic model.
- ``update_pair`` moves ability UP and difficulty DOWN on a correct response, and
  the reverse on an incorrect one (the two move symmetrically toward the outcome).
- ``uncertainty_k`` provides a shrinking learning rate K = base / (1 + n*decay)
  so early observations move the estimate fast and later ones fine-tune it
  (uncertainty reduction with experience).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

# Scale constant for the logistic. 400 is the conventional Elo scale; a 400-point
# ability advantage => ~0.909 expected score.
ELO_SCALE: float = 400.0

# Default K factors (sensitivity of one update).
DEFAULT_K_ABILITY: float = 32.0
DEFAULT_K_ITEM: float = 16.0


def expected_score(ability: float, difficulty: float) -> float:
    """Logistic expected score: 1 / (1 + 10**((difficulty - ability)/400)).

    Equal ability and difficulty -> 0.5. Higher ability -> higher expected score.
    """
    return 1.0 / (1.0 + 10.0 ** ((difficulty - ability) / ELO_SCALE))


def uncertainty_k(base: float, n_updates: int, decay: float = 0.05) -> float:
    """An uncertainty-reducing K that shrinks with the number of prior updates.

    K = base / (1 + n_updates * decay). With more observations the estimate is
    more certain, so each new observation moves it less.
    """
    return base / (1.0 + n_updates * decay)


def update_pair(
    ability: float,
    difficulty: float,
    score: float,
    k_ability: float = DEFAULT_K_ABILITY,
    k_item: float = DEFAULT_K_ITEM,
) -> Tuple[float, float]:
    """One joint Elo update. ``score`` in [0,1] (1=correct, 0=wrong, partials ok).

    Returns (new_ability, new_difficulty). The residual (score - expected) drives
    both: ability rises and difficulty falls when the learner outperforms the
    prediction, and vice versa.
    """
    exp = expected_score(ability, difficulty)
    residual = score - exp
    new_ability = ability + k_ability * residual
    new_difficulty = difficulty - k_item * residual
    return new_ability, new_difficulty


def estimate_ability_from_responses(
    responses: Sequence[Tuple[float, bool]],
    start: float = 0.0,
    k_base: float = DEFAULT_K_ABILITY,
    decay: float = 0.05,
) -> float:
    """Sequential-Elo cold-start ability estimate (placement).

    ``responses`` is a list of (item_difficulty, correct). Item difficulties are
    treated as FIXED (placement anchors), so only the learner's ability moves.
    K shrinks across the sequence so the estimate stabilises (Glickman-style
    uncertainty reduction). More-correct response sets yield higher estimates.
    """
    ability = start
    for n, (difficulty, correct) in enumerate(responses):
        exp = expected_score(ability, difficulty)
        score = 1.0 if correct else 0.0
        k = uncertainty_k(k_base, n, decay)
        ability = ability + k * (score - exp)
    return ability


def expected_scores_over_items(ability: float, difficulties: List[float]) -> List[float]:
    """Convenience: expected score against a list of item difficulties."""
    return [expected_score(ability, d) for d in difficulties]
