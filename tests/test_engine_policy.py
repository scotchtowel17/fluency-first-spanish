from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.contracts import (
    MASTERY_THRESHOLD,
    TARGET_SUCCESS_RATE,
    Attempt,
    BKTState,
    FSRSState,
    ItemType,
    LearnerModelState,
    Rating,
)
from app.data import build_curriculum
from app.engine.fsrs import review
from app.engine.policy import SequencingPolicy, update_after_attempt

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def cur_items():
    return build_curriculum()


@pytest.fixture
def learner():
    return LearnerModelState(learner_id="L1", created_at=NOW, updated_at=NOW)


def _master(learner, curriculum, kc_id):
    st = learner.ensure_bkt(kc_id, curriculum.kcs[kc_id].default_bkt)
    learner.bkt[kc_id] = BKTState(
        kc_id=kc_id, params=st.params, p_mastery=0.99, opportunities=10
    )


def test_select_respects_outer_fringe_no_unmet_prereqs(cur_items, learner):
    curriculum, items = cur_items
    policy = SequencingPolicy()
    decision = policy.select_next(learner, curriculum, items, NOW)
    assert decision is not None
    # the chosen KC must have all prerequisites mastered (empty for a fresh learner)
    prereqs = curriculum.prereq_graph.prerequisites_of(decision.kc_id)
    assert prereqs.issubset(learner.mastered_kcs())


def test_never_offers_kc_with_unmet_prereqs_after_partial_progress(cur_items, learner):
    curriculum, items = cur_items
    policy = SequencingPolicy()
    # master a handful of root KCs
    for kc_id in list(curriculum.kcs)[:5]:
        if not curriculum.prereq_graph.prerequisites_of(kc_id):
            _master(learner, curriculum, kc_id)
    for _ in range(30):
        d = policy.select_next(learner, curriculum, items, NOW)
        if d is None:
            break
        prereqs = curriculum.prereq_graph.prerequisites_of(d.kc_id)
        assert prereqs.issubset(learner.mastered_kcs()), (d.kc_id, prereqs)
        # advance: pretend mastered so we explore deeper fringe
        _master(learner, curriculum, d.kc_id)


def test_new_material_predicted_success_near_target(cur_items, learner):
    curriculum, items = cur_items
    policy = SequencingPolicy()
    decision = policy.select_next(learner, curriculum, items, NOW)
    assert decision is not None
    assert decision.kind == "new"
    assert decision.predicted_success is not None
    # among all servable fringe items, the chosen one is the closest to target
    from app.engine.policy import predicted_success
    mastered = learner.mastered_kcs()
    fringe = curriculum.prereq_graph.outer_fringe(mastered)
    dists = []
    for kc_id in fringe:
        for iid in curriculum.q_matrix.items_for_kc(kc_id):
            it = items.get(iid)
            if it is None or not it.is_servable:
                continue
            ps = predicted_success(learner, it, kc_id, curriculum)
            dists.append(abs(ps - TARGET_SUCCESS_RATE))
    assert abs(decision.predicted_success - TARGET_SUCCESS_RATE) <= min(dists) + 1e-9


def test_due_review_surfaces_before_new_material(cur_items, learner):
    curriculum, items = cur_items
    policy = SequencingPolicy()
    # create a due, non-NEW card for an arbitrary KC
    kc_id = "lex.casa"
    card = learner.ensure_card(kc_id)
    reviewed = review(card, Rating.GOOD, NOW - timedelta(days=10))
    # force it overdue
    learner.cards[kc_id] = reviewed
    assert reviewed.state != FSRSState.NEW
    assert reviewed.is_due(NOW)

    decision = policy.select_next(learner, curriculum, items, NOW)
    assert decision is not None
    assert decision.kind == "review"
    assert decision.kc_id == kc_id


def test_most_overdue_review_chosen(cur_items, learner):
    curriculum, items = cur_items
    policy = SequencingPolicy()
    a = review(learner.ensure_card("lex.casa"), Rating.GOOD, NOW - timedelta(days=5))
    b = review(learner.ensure_card("lex.agua"), Rating.GOOD, NOW - timedelta(days=40))
    learner.cards["lex.casa"] = a
    learner.cards["lex.agua"] = b
    decision = policy.select_next(learner, curriculum, items, NOW)
    assert decision.kind == "review"
    assert decision.kc_id == "lex.agua"  # most overdue


def test_slip_returns_reprompt_not_new_teach(cur_items, learner):
    curriculum, items = cur_items
    policy = SequencingPolicy()
    kc_id = "lex.casa"
    _master(learner, curriculum, kc_id)
    # pick a servable productive item for that KC
    item_id = None
    for iid in curriculum.q_matrix.items_for_kc(kc_id):
        if items[iid].is_servable:
            item_id = iid
            break
    assert item_id is not None
    item = items[item_id]
    slip_attempt = Attempt(
        item_id=item.id, kc_ids=[kc_id], learner_id="L1",
        item_type=item.item_type, skill=item.skill, correct=False, score=0.0,
        timestamp=NOW, was_slip=True,
    )
    decision = policy.select_next(learner, curriculum, items, NOW, last_attempt=slip_attempt)
    assert decision is not None
    assert decision.kind == "slip_reprompt"
    assert decision.item_id == item.id


def test_update_after_attempt_emits_mastery_advance(cur_items, learner):
    curriculum, items = cur_items
    # an item whose KC we can drive to mastery
    kc_id = "lex.casa"
    item_id = next(
        iid for iid in curriculum.q_matrix.items_for_kc(kc_id) if items[iid].is_servable
    )
    item = items[item_id]
    saw_mastery = False
    now = NOW
    for _ in range(60):
        now = now + timedelta(minutes=3)
        attempt = Attempt(
            item_id=item.id, kc_ids=item.kc_ids, learner_id="L1",
            item_type=item.item_type, skill=item.skill, correct=True, score=1.0,
            timestamp=now,
        )
        events = update_after_attempt(learner, item, attempt, now, curriculum)
        if any(e.type.name == "MASTERY_ADVANCE" for e in events):
            saw_mastery = True
            break
    assert saw_mastery
    assert kc_id in learner.mastered_kcs()


def test_update_after_attempt_slip_event(cur_items, learner):
    curriculum, items = cur_items
    kc_id = "lex.casa"
    _master(learner, curriculum, kc_id)
    item_id = next(
        iid for iid in curriculum.q_matrix.items_for_kc(kc_id) if items[iid].is_servable
    )
    item = items[item_id]
    attempt = Attempt(
        item_id=item.id, kc_ids=[kc_id], learner_id="L1",
        item_type=item.item_type, skill=item.skill, correct=False, score=0.0,
        timestamp=NOW,
    )
    events = update_after_attempt(learner, item, attempt, NOW, curriculum)
    assert any(e.type.name == "SLIP_DETECTED" for e in events)
    assert attempt.was_slip is True


def test_update_after_attempt_wheel_spin_flag(cur_items, learner):
    curriculum, items = cur_items
    # Use a ROOT KC (no prerequisites) — wheel-spin applies to KCs the learner can
    # actually access; the prerequisite gate (correctly) skips locked KCs entirely.
    kc_id = "lex.casa"
    assert not curriculum.prereq_graph.prerequisites_of(kc_id)
    item_id = next(
        iid for iid in curriculum.q_matrix.items_for_kc(kc_id)
        if items[iid].is_servable and items[iid].kc_ids == [kc_id]
    )
    item = items[item_id]
    flagged = False
    now = NOW
    for _ in range(15):
        now = now + timedelta(minutes=3)
        attempt = Attempt(
            item_id=item.id, kc_ids=item.kc_ids, learner_id="L1",
            item_type=item.item_type, skill=item.skill, correct=False, score=0.0,
            timestamp=now,
        )
        events = update_after_attempt(learner, item, attempt, now, curriculum)
        if any(e.type.name == "WHEEL_SPIN_FLAG" for e in events):
            flagged = True
            break
    assert flagged


def test_determinism_same_inputs_same_decision(cur_items, learner):
    curriculum, items = cur_items
    policy = SequencingPolicy()
    d1 = policy.select_next(learner, curriculum, items, NOW)
    d2 = policy.select_next(learner, curriculum, items, NOW)
    assert d1 == d2
