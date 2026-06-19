"""Battle-testing: long-run engine invariants, edge-case fuzzing, API robustness.

These are intentionally adversarial: drive the engine for thousands of steps and
assert nothing can violate the model's invariants, hammer the API with malformed
and out-of-order calls and assert it never 500s, and confirm bounds/idempotency.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.contracts import (
    Attempt,
    EventType,
    LearnerModelState,
    MASTERY_THRESHOLD,
)
from app.data import build_curriculum
from app.engine import (
    SequencingPolicy,
    expected_score,
    rating_from_outcome,
    review,
    update_after_attempt,
    update_bkt,
)
from app.contracts import BKTState, BKTParams, FSRSCard

NOW0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _check_learner_invariants(learner: LearnerModelState, ever_mastered: set, curriculum) -> None:
    for kc_id, st in learner.bkt.items():
        assert 0.0 <= st.p_mastery <= 1.0, f"{kc_id} p_mastery out of range: {st.p_mastery}"
        assert st.opportunities >= 0
        assert st.consecutive_unmastered >= 0
    for kc_id, card in learner.cards.items():
        assert card.stability >= 0.0, f"{kc_id} negative stability"
        assert card.difficulty == 0.0 or 1.0 <= card.difficulty <= 10.0, f"{kc_id} difficulty {card.difficulty}"
        assert card.lapses >= 0 and card.reps >= 0
    # bounded rolling windows
    assert len(learner.rolling_accuracy.values) <= learner.rolling_accuracy.maxlen
    assert len(learner.new_material_success.values) <= learner.new_material_success.maxlen
    # prerequisite invariant: a mastered KC's prereqs must have been mastered too
    for kc_id in ever_mastered:
        prereqs = curriculum.prereq_graph.prerequisites_of(kc_id)
        assert prereqs.issubset(ever_mastered), f"{kc_id} mastered before prereqs {prereqs - ever_mastered}"


def _drive(correct_fn, n_steps, seed=0):
    """Drive one learner through policy+engine; return (learner, log_of_events, steps_taken)."""
    curriculum, items = build_curriculum()
    items = {iid: it.model_copy(deep=True) for iid, it in items.items()}
    policy = SequencingPolicy()
    learner = LearnerModelState(learner_id="stress", created_at=NOW0, updated_at=NOW0)
    rng = random.Random(seed)
    last_attempt = None
    ever_mastered: set = set()
    now = NOW0
    events = []
    steps = 0
    for _ in range(n_steps):
        now = now + timedelta(minutes=3)
        decision = policy.select_next(learner, curriculum, items, now, last_attempt)
        if decision is None:
            break
        steps += 1
        item = items[decision.item_id]
        correct = correct_fn(rng, decision)
        primary = item.kc_ids[0]
        pre = learner.bkt.get(primary)
        attempt = Attempt(
            item_id=item.id, kc_ids=list(item.kc_ids), learner_id="stress",
            item_type=item.item_type, skill=item.skill, response="x", correct=correct,
            score=1.0 if correct else 0.0, latency_ms=1500,
            is_first_exposure=(pre is None or pre.opportunities == 0), timestamp=now,
        )
        evs = update_after_attempt(learner, item, attempt, now, curriculum)
        events.extend(evs)
        last_attempt = attempt
        ever_mastered |= learner.mastered_kcs()
        _check_learner_invariants(learner, ever_mastered, curriculum)
    return learner, events, steps


def test_longrun_correct_learner_terminates_and_masters():
    learner, events, steps = _drive(lambda rng, d: True, n_steps=4000)
    # a perfect learner must eventually exhaust the fringe (policy returns None)
    assert steps < 4000, "policy never terminated for a perfect learner (possible loop)"
    assert len(learner.mastered_kcs()) >= 40
    assert any(e.type == EventType.MASTERY_ADVANCE for e in events)


def test_longrun_struggling_learner_flags_wheelspin_no_crash():
    learner, events, steps = _drive(lambda rng, d: False, n_steps=400)
    # never masters; wheel-spin must fire; no invariant violations (asserted in _drive)
    assert len(learner.mastered_kcs()) == 0
    assert any(e.type == EventType.WHEEL_SPIN_FLAG for e in events)


def test_longrun_noisy_learner_stable():
    # 80% correct, noisy — should make progress without blowing up
    learner, events, steps = _drive(lambda rng, d: rng.random() < 0.8, n_steps=2000, seed=7)
    assert all(0.0 <= st.p_mastery <= 1.0 for st in learner.bkt.values())


def test_fsrs_fuzz_bounds():
    rng = random.Random(3)
    card = FSRSCard(kc_id="x")
    now = NOW0
    for _ in range(500):
        rating = rating_from_outcome(rng.random() < 0.7, rng.randint(200, 9000), rng.choice([None, 5, 30]))
        now = now + timedelta(days=rng.randint(1, 30))
        card = review(card, rating, now)
        assert card.stability >= 0.0
        assert 1.0 <= card.difficulty <= 10.0
        assert card.due is not None and card.due >= now


def test_bkt_fuzz_bounded_and_saturates():
    st = BKTState(kc_id="x", params=BKTParams())
    rng = random.Random(11)
    for _ in range(300):
        st, tele = update_bkt(st, rng.random() < 0.85)
        assert 0.0 <= st.p_mastery <= 1.0
        assert 0.0 <= tele["p_correct_pred"] <= 1.0
    # mostly-correct stream should drive mastery high
    st2 = BKTState(kc_id="y", params=BKTParams())
    for _ in range(40):
        st2, _ = update_bkt(st2, True)
    assert st2.p_mastery >= MASTERY_THRESHOLD


def test_elo_extremes_bounded():
    for a in (-5000, -100, 0, 100, 5000):
        for d in (-5000, 0, 5000):
            e = expected_score(a, d)
            assert 0.0 <= e <= 1.0


# --------------------------------------------------------------------------- #
# API robustness
# --------------------------------------------------------------------------- #
client = TestClient(app)


def _new_learner():
    return client.post("/api/onboarding", json={"domains": ["travel"]}).json()["learner_id"]


def test_api_unknown_learner_everywhere_404():
    for path in ["/api/placement/NO/next", "/api/session/NO/next", "/api/dashboard/NO",
                 "/api/production/NO/tasks"]:
        assert client.get(path).status_code == 404, path
    assert client.post("/api/session/NO/attempt", json={"item_id": "item.x"}).status_code == 404
    assert client.post("/api/production/NO/start", json={"can_do_kc": "func.order_food"}).status_code == 404


def test_api_attempt_unknown_item_404_not_500():
    lid = _new_learner()
    r = client.post(f"/api/session/{lid}/attempt", json={"item_id": "item.does_not_exist"})
    assert r.status_code == 404


def test_api_production_submit_before_start_404():
    lid = _new_learner()
    r = client.post(f"/api/production/{lid}/submit", json={"item_id": "item.x", "transcript": "hola"})
    assert r.status_code == 404


def test_api_reproduce_before_debrief_no_crash():
    lid = _new_learner()
    r = client.post(f"/api/production/{lid}/reproduce", json={"text": "hola", "target_form": "x"})
    assert r.status_code == 200 and r.json()["closed"] is False


def test_api_practice_works_without_placement():
    # placement seeds ability but practice must not hard-require it (no dead end)
    lid = _new_learner()
    nxt = client.get(f"/api/session/{lid}/next").json()
    assert nxt["done"] is False and nxt["item"] is not None


def test_api_placement_finalize_is_idempotent():
    lid = _new_learner()
    while not client.get(f"/api/placement/{lid}/next").json()["done"]:
        # respond to advance
        cur = client.get(f"/api/placement/{lid}/next").json()
        if cur["done"]:
            break
        client.post(f"/api/placement/{lid}/respond", json={"item_id": cur["item"]["id"], "response": "x"})
    # call next several more times after done
    for _ in range(5):
        assert client.get(f"/api/placement/{lid}/next").json()["done"] is True
    from app.api import session as s
    log = s.STORE.get(lid).log
    assert len(log.of_type(EventType.PLACEMENT_DONE)) == 1, "placement finalized more than once"
    # exactly one baseline MEASUREMENT from placement
    measurements = log.of_type(EventType.MEASUREMENT)
    assert len(measurements) == 1


def test_api_oversize_input_rejected_422():
    lid = _new_learner()
    huge = "a" * 50_000
    r = client.post(f"/api/session/{lid}/attempt", json={"item_id": "item.x", "response": huge})
    assert r.status_code == 422
    r2 = client.post("/api/onboarding", json={"ideal_l2_self": huge})
    assert r2.status_code == 422


def test_api_malformed_onboarding_defaults_gracefully():
    r = client.post("/api/onboarding", json={"dialect": "klingon", "formality": "??", "domains": ["nonsense"]})
    assert r.status_code == 200  # _safe_enum falls back; no crash


def test_api_learner_isolation():
    a = _new_learner()
    b = _new_learner()
    assert a != b
    # drive A through several correct attempts; B must stay untouched
    for _ in range(8):
        nxt = client.get(f"/api/session/{a}/next").json()
        if nxt["done"]:
            break
        from app.api import session as s
        it = s.STORE.get(a).items[nxt["item"]["id"]]
        ans = it.expected[0] if it.expected else "x"
        client.post(f"/api/session/{a}/attempt", json={"item_id": it.id, "response": ans, "latency_ms": 1000})
    da = client.get(f"/api/dashboard/{a}").json()
    db = client.get(f"/api/dashboard/{b}").json()
    assert db["kc_total"] == 0  # B never practiced
    assert da["kc_total"] >= 1
