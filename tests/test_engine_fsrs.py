from __future__ import annotations

import math
from datetime import datetime, timezone

from app.contracts import FSRSCard, FSRSParameters, FSRSState, Rating
from app.engine.fsrs import (
    init_difficulty,
    init_stability,
    next_difficulty,
    next_interval,
    rating_from_outcome,
    retrievability,
    review,
)

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_retrievability_at_stability_is_090():
    for S in (1.0, 5.0, 12.34, 100.0):
        assert math.isclose(retrievability(S, S), 0.9, rel_tol=1e-9)


def test_retrievability_decreases_with_time():
    S = 10.0
    assert retrievability(1.0, S) > retrievability(5.0, S) > retrievability(20.0, S)


def test_next_interval_at_090_is_about_stability():
    for S in (1.0, 3.0, 10.0, 50.0):
        assert next_interval(S, 0.90) == round(S)


def test_next_interval_clamped_to_min_one():
    assert next_interval(0.1, 0.90) == 1


def test_init_difficulty_and_stability_in_range():
    for g in (1, 2, 3, 4):
        d = init_difficulty(g)
        assert 1.0 <= d <= 10.0
        assert init_stability(g) > 0.0


def test_difficulty_stays_in_range_over_many_reviews():
    card = FSRSCard(kc_id="lex.x")
    card = review(card, Rating.GOOD, NOW)
    now = card.due
    for _ in range(50):
        card = review(card, Rating.GOOD, now)
        assert 1.0 <= card.difficulty <= 10.0
        now = card.due
    # also exercise next_difficulty bounds directly
    for g in (1, 2, 3, 4):
        assert 1.0 <= next_difficulty(10.0, g) <= 10.0
        assert 1.0 <= next_difficulty(1.0, g) <= 10.0


def test_good_review_increases_stability_and_sets_due_later():
    card = FSRSCard(kc_id="lex.x")
    first = review(card, Rating.GOOD, NOW)
    assert first.state == FSRSState.REVIEW
    assert first.due is not None and first.due > NOW
    second = review(first, Rating.GOOD, first.due)
    assert second.stability > first.stability
    assert second.due > first.due


def test_again_increments_lapses_and_shortens_interval():
    card = FSRSCard(kc_id="lex.x")
    good = review(card, Rating.GOOD, NOW)
    good2 = review(good, Rating.GOOD, good.due)  # build up stability/interval
    lapse = review(good2, Rating.AGAIN, good2.due)
    assert lapse.lapses == good2.lapses + 1
    assert lapse.stability <= good2.stability
    assert lapse.scheduled_days <= good2.scheduled_days
    assert lapse.state == FSRSState.RELEARNING


def test_multi_review_sequence_grows_interval():
    card = FSRSCard(kc_id="lex.x")
    intervals = []
    now = NOW
    for _ in range(5):
        card = review(card, Rating.GOOD, now)
        intervals.append(card.scheduled_days)
        now = card.due
    # the scheduled interval grows across successive successful reviews
    assert intervals == sorted(intervals)
    assert intervals[-1] > intervals[0]


def test_rating_from_outcome_thresholds():
    assert rating_from_outcome(False, 1000, 8) == Rating.AGAIN
    assert rating_from_outcome(True, None, None) == Rating.GOOD
    assert rating_from_outcome(True, 2000, 8) == Rating.EASY    # 25% of limit
    assert rating_from_outcome(True, 7600, 8) == Rating.HARD     # 95% of limit
    assert rating_from_outcome(True, 6000, 8) == Rating.GOOD     # 75% of limit


def test_new_card_again_goes_to_learning():
    card = FSRSCard(kc_id="lex.x")
    out = review(card, Rating.AGAIN, NOW)
    assert out.lapses == 1
    assert out.state == FSRSState.LEARNING
