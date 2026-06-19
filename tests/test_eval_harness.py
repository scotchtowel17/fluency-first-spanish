"""Workstream F tests — evaluation & Goodhart harness."""
from __future__ import annotations

from datetime import timedelta

import pytest

from app.contracts import (
    Attempt,
    Event,
    EventLog,
    EventType,
    BKTState,
    BKTParams,
    ItemType,
    Skill,
)
from app.eval import (
    ABTest,
    abroca,
    carelessness,
    divergence,
    gaming,
    make_flag_event,
    replay,
    wheel_spinning,
)
from tests.conftest import FIXED_NOW


# --------------------------------------------------------------------------- replay


def _measurement(learner_id, ts, ei, c_test, fluency):
    return Event(
        type=EventType.MEASUREMENT,
        learner_id=learner_id,
        timestamp=ts,
        payload={"ei": ei, "c_test": c_test, "fluency": fluency},
    )


def _attempt_event(learner_id, ts, score, correct=True):
    return Event(
        type=EventType.ATTEMPT,
        learner_id=learner_id,
        timestamp=ts,
        payload={"score": score, "correct": correct},
    )


def test_replay_positive_delayed_gain():
    log = EventLog()
    log.append(_measurement("L1", FIXED_NOW, ei=0.40, c_test=0.45, fluency=0.30))
    log.append(
        _measurement(
            "L1", FIXED_NOW + timedelta(days=30), ei=0.60, c_test=0.62, fluency=0.50
        )
    )
    log.append(_attempt_event("L1", FIXED_NOW + timedelta(hours=1), 0.8))
    log.append(_attempt_event("L1", FIXED_NOW + timedelta(hours=2), 1.0))

    m = replay(log)
    assert m["delayed_gain"] is not None
    assert m["delayed_gain"] > 0
    # pre composite = (.40+.45+.30)/3 = .3833; post = (.60+.62+.50)/3 = .5733
    assert m["delayed_gain"] == pytest.approx(0.19, abs=1e-2)
    assert m["fluency_delta"] == pytest.approx(0.20, abs=1e-9)
    assert m["ei_delta"] == pytest.approx(0.20, abs=1e-9)
    assert m["n_attempts"] == 2
    assert m["rolling_accuracy"] == pytest.approx(0.9, abs=1e-9)


def test_replay_no_measurements_gives_none_gain():
    log = EventLog()
    log.append(_attempt_event("L1", FIXED_NOW, 0.5))
    m = replay(log)
    assert m["delayed_gain"] is None
    assert m["n_attempts"] == 1


# ------------------------------------------------------------------------ divergence


def test_divergence_true_on_rising_speed_falling_accuracy():
    speed = [3.0, 3.2, 3.5]  # +16.7%
    acc = [0.85, 0.80, 0.74]  # -0.11 absolute
    assert divergence(speed, acc) is True


def test_divergence_false_when_both_improve():
    speed = [3.0, 3.3, 3.6]
    acc = [0.70, 0.78, 0.86]  # accuracy rising -> not divergence
    assert divergence(speed, acc) is False


def test_divergence_false_when_speed_flat():
    speed = [3.0, 3.0, 3.0]
    acc = [0.85, 0.80, 0.74]
    assert divergence(speed, acc) is False


def test_divergence_false_on_short_history():
    assert divergence([3.0], [0.8]) is False


# ----------------------------------------------------------------- wheel_spinning


def _attempt(learner_id="L1", correct=False, latency_ms=2000, score=0.0,
             pre_mastery=None, post_mastery=None, was_slip=False):
    return Attempt(
        item_id="i1",
        kc_ids=["kc1"],
        learner_id=learner_id,
        item_type=ItemType.PRODUCTIVE_RECALL,
        skill=Skill.SPEAKING,
        response="x",
        correct=correct,
        score=score,
        latency_ms=latency_ms,
        timestamp=FIXED_NOW,
        pre_mastery=pre_mastery,
        post_mastery=post_mastery,
        was_slip=was_slip,
    )


def test_wheel_spinning_flags_at_nine_from_bkt_state():
    st = BKTState(kc_id="kc1", params=BKTParams(), p_mastery=0.40,
                  opportunities=9, consecutive_unmastered=9)
    assert wheel_spinning(st) is True

    st8 = BKTState(kc_id="kc1", params=BKTParams(), p_mastery=0.40,
                   opportunities=8, consecutive_unmastered=8)
    assert wheel_spinning(st8) is False


def test_wheel_spinning_false_when_mastered():
    st = BKTState(kc_id="kc1", params=BKTParams(), p_mastery=0.97,
                  opportunities=20, consecutive_unmastered=0)
    assert wheel_spinning(st) is False


def test_wheel_spinning_from_attempts_list():
    attempts = [_attempt() for _ in range(9)]
    assert wheel_spinning(attempts) is True
    assert wheel_spinning(attempts[:8]) is False


# ------------------------------------------------------------------------- gaming


def test_gaming_flags_fast_and_wrong():
    attempts = [_attempt(correct=False, latency_ms=200)]
    assert gaming(attempts) is True


def test_gaming_ignores_fast_and_correct():
    attempts = [_attempt(correct=True, latency_ms=200, score=1.0)]
    assert gaming(attempts) is False


def test_gaming_ignores_slow_and_wrong():
    attempts = [_attempt(correct=False, latency_ms=5000)]
    assert gaming(attempts) is False


# -------------------------------------------------------------------- carelessness


def test_carelessness_flags_mastered_kc_miss_via_slip_flag():
    attempts = [_attempt(correct=False, was_slip=True)]
    assert carelessness(attempts) is True


def test_carelessness_flags_mastered_kc_miss_via_pre_mastery():
    attempts = [_attempt(correct=False, pre_mastery=0.96)]
    assert carelessness(attempts) is True


def test_carelessness_false_on_unmastered_miss():
    attempts = [_attempt(correct=False, pre_mastery=0.40)]
    assert carelessness(attempts) is False


# ------------------------------------------------------------------ make_flag_event


def test_make_flag_event_maps_detector_to_event_type():
    ev = make_flag_event("divergence", "L1", FIXED_NOW, payload={"k": 1})
    assert ev.type == EventType.DIVERGENCE_FLAG
    assert ev.learner_id == "L1"
    assert ev.payload["detector"] == "divergence"
    assert ev.payload["k"] == 1

    assert make_flag_event("gaming", "L1", FIXED_NOW).type == EventType.GAMING_FLAG
    assert make_flag_event("wheel_spinning", "L1", FIXED_NOW).type == EventType.WHEEL_SPIN_FLAG
    assert make_flag_event("carelessness", "L1", FIXED_NOW).type == EventType.CARELESS_FLAG

    with pytest.raises(ValueError):
        make_flag_event("bogus", "L1", FIXED_NOW)


# ----------------------------------------------------------------------- ABTest


def test_abtest_assign_is_deterministic_and_binary():
    a1 = ABTest.assign("learner-123")
    a2 = ABTest.assign("learner-123")
    assert a1 == a2
    assert a1 in ("A", "B")
    # Across many ids both arms are used.
    arms = {ABTest.assign(f"learner-{i}") for i in range(50)}
    assert arms == {"A", "B"}


def _arm_log(learner_id, pre, post, n_sessions, n_attempts):
    log = EventLog()
    log.append(_measurement(learner_id, FIXED_NOW, ei=pre, c_test=pre, fluency=pre))
    log.append(
        _measurement(learner_id, FIXED_NOW + timedelta(days=30),
                     ei=post, c_test=post, fluency=post)
    )
    for s in range(n_sessions):
        log.append(Event(type=EventType.SESSION_START, learner_id=learner_id,
                          timestamp=FIXED_NOW + timedelta(hours=s)))
    for a in range(n_attempts):
        log.append(_attempt_event(learner_id, FIXED_NOW + timedelta(minutes=a), 0.8))
    return log


def test_abtest_rejects_goodhart_arm():
    # B has MUCH higher engagement (more sessions per attempt) but no extra learning.
    ab = ABTest()
    ab.add_arm_log("A", _arm_log("LA", pre=0.40, post=0.60, n_sessions=2, n_attempts=20))
    ab.add_arm_log("B", _arm_log("LB", pre=0.40, post=0.60, n_sessions=10, n_attempts=20))
    result = ab.evaluate()
    assert result["decision"] == "reject_B"
    assert result["engagement_B"] > result["engagement_A"]
    assert result["goodhart_guard_triggered"] is True


def test_abtest_accepts_higher_delayed_gain():
    ab = ABTest()
    ab.add_arm_log("A", _arm_log("LA", pre=0.40, post=0.55, n_sessions=5, n_attempts=20))
    ab.add_arm_log("B", _arm_log("LB", pre=0.40, post=0.70, n_sessions=5, n_attempts=20))
    result = ab.evaluate()
    assert result["decision"] == "accept_B"
    assert result["delayed_gain_B"] > result["delayed_gain_A"]
    assert result["goodhart_guard_triggered"] is False


# ----------------------------------------------------------------------- abroca


def test_abroca_returns_numeric_on_toy_two_subgroup_data():
    records = [
        # subgroup g0 — well separated scores
        {"subgroup": "g0", "y_true": 1, "score": 0.9},
        {"subgroup": "g0", "y_true": 1, "score": 0.8},
        {"subgroup": "g0", "y_true": 0, "score": 0.2},
        {"subgroup": "g0", "y_true": 0, "score": 0.1},
        # subgroup g1 — poorly separated (worse ranking)
        {"subgroup": "g1", "y_true": 1, "score": 0.55},
        {"subgroup": "g1", "y_true": 1, "score": 0.45},
        {"subgroup": "g1", "y_true": 0, "score": 0.6},
        {"subgroup": "g1", "y_true": 0, "score": 0.5},
    ]
    out = abroca(records, baseline_subgroup="g0")
    assert out["g0"] == 0.0
    assert isinstance(out["g1"], float)
    assert out["g1"] > 0.0
    assert 0.0 <= out["g1"] <= 1.0
