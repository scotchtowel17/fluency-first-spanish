from __future__ import annotations

import math

from app.engine.elo import (
    DEFAULT_K_ABILITY,
    estimate_ability_from_responses,
    expected_score,
    uncertainty_k,
    update_pair,
)


def test_equal_ability_difficulty_is_half():
    assert expected_score(0.0, 0.0) == 0.5
    assert expected_score(250.0, 250.0) == 0.5


def test_higher_ability_higher_expected():
    low = expected_score(0.0, 100.0)
    mid = expected_score(100.0, 100.0)
    high = expected_score(200.0, 100.0)
    assert low < mid < high
    assert mid == 0.5


def test_400_point_gap_is_known_value():
    # A 400-point ability advantage => ~0.909 under the logistic.
    assert math.isclose(expected_score(400.0, 0.0), 1.0 / (1.0 + 10.0 ** -1.0))


def test_hand_checked_update_correct():
    # ability==difficulty -> expected 0.5; correct (score 1) with K=32/16.
    a, d = update_pair(0.0, 0.0, 1.0, k_ability=32.0, k_item=16.0)
    # residual = 1 - 0.5 = 0.5
    assert math.isclose(a, 0.0 + 32.0 * 0.5)   # +16
    assert math.isclose(d, 0.0 - 16.0 * 0.5)   # -8
    # ability rose, difficulty fell
    assert a > 0.0 and d < 0.0


def test_hand_checked_update_incorrect_symmetry():
    a, d = update_pair(0.0, 0.0, 0.0, k_ability=32.0, k_item=16.0)
    assert math.isclose(a, -16.0)
    assert math.isclose(d, 8.0)


def test_uncertainty_k_shrinks():
    k0 = uncertainty_k(DEFAULT_K_ABILITY, 0)
    k5 = uncertainty_k(DEFAULT_K_ABILITY, 5)
    k50 = uncertainty_k(DEFAULT_K_ABILITY, 50)
    assert k0 == DEFAULT_K_ABILITY
    assert k0 > k5 > k50


def test_estimate_ability_rises_with_more_correct():
    difficulties = [0.0, 100.0, 200.0, -100.0, 50.0]
    mostly_wrong = estimate_ability_from_responses(
        [(d, False) for d in difficulties]
    )
    mixed = estimate_ability_from_responses(
        [(d, i % 2 == 0) for i, d in enumerate(difficulties)]
    )
    mostly_right = estimate_ability_from_responses(
        [(d, True) for d in difficulties]
    )
    assert mostly_wrong < mixed < mostly_right


def test_all_correct_estimate_is_positive():
    est = estimate_ability_from_responses([(0.0, True), (0.0, True), (0.0, True)])
    assert est > 0.0
