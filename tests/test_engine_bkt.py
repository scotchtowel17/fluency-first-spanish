from __future__ import annotations

import math

from app.contracts import MASTERY_THRESHOLD, BKTParams, BKTState
from app.engine.bkt import p_correct, posterior, update_bkt


def _state(p_mastery, guess=0.20, slip=0.08, learn=0.20, opportunities=1):
    params = BKTParams(p_init=0.15, p_learn=learn, p_guess=guess, p_slip=slip)
    # opportunities>=1 so model_post_init does not reseed p_mastery
    return BKTState(kc_id="lex.x", params=params, p_mastery=p_mastery, opportunities=opportunities)


def test_p_correct_formula():
    params = BKTParams(p_guess=0.20, p_slip=0.08)
    p = 0.4
    expected = p * (1 - 0.08) + (1 - p) * 0.20
    assert math.isclose(p_correct(p, params), expected)


def test_hand_computed_posterior_and_next_on_correct():
    # p=0.4, guess=0.2, slip=0.08, correct=True
    params = BKTParams(p_guess=0.20, p_slip=0.08, p_learn=0.20)
    num = 0.4 * (1 - 0.08)
    den = 0.4 * (1 - 0.08) + (1 - 0.4) * 0.20
    p_cond = num / den
    assert math.isclose(posterior(0.4, params, True), p_cond)
    assert math.isclose(p_cond, 0.7540983606557378)

    st = _state(0.4)
    new_st, tele = update_bkt(st, correct=True)
    p_next = p_cond + (1 - p_cond) * 0.20
    assert math.isclose(new_st.p_mastery, p_next)
    assert math.isclose(new_st.p_mastery, 0.8032786885245902)
    assert math.isclose(tele["pre_mastery"], 0.4)
    assert math.isclose(tele["post_mastery"], new_st.p_mastery)
    assert math.isclose(tele["p_correct_pred"], 0.4 * 0.92 + 0.6 * 0.20)


def test_posterior_on_incorrect():
    params = BKTParams(p_guess=0.20, p_slip=0.08)
    p = 0.4
    num = p * 0.08
    den = p * 0.08 + (1 - p) * (1 - 0.20)
    assert math.isclose(posterior(p, params, False), num / den)


def test_repeated_correct_monotone_and_crosses_threshold():
    st = _state(0.15, opportunities=1)
    prev = st.p_mastery
    crossed = False
    for _ in range(40):
        st, tele = update_bkt(st, correct=True)
        assert st.p_mastery >= prev - 1e-12  # monotone non-decreasing
        prev = st.p_mastery
        if st.p_mastery >= MASTERY_THRESHOLD:
            crossed = True
    assert crossed
    assert st.mastered


def test_was_slip_only_when_pre_mastered_and_wrong():
    # not mastered + wrong -> not a slip
    st = _state(0.5)
    _, tele = update_bkt(st, correct=False)
    assert tele["was_slip"] is False

    # mastered + wrong -> slip
    mastered = _state(0.97)
    assert mastered.mastered
    _, tele2 = update_bkt(mastered, correct=False)
    assert tele2["was_slip"] is True

    # mastered + correct -> not a slip
    _, tele3 = update_bkt(_state(0.97), correct=True)
    assert tele3["was_slip"] is False


def test_consecutive_unmastered_increments_then_resets():
    st = _state(0.15, opportunities=1)
    # a couple of wrong answers keep it unmastered -> counter grows
    st, _ = update_bkt(st, correct=False)
    c1 = st.consecutive_unmastered
    st, _ = update_bkt(st, correct=False)
    assert st.consecutive_unmastered == c1 + 1
    # drive to mastery -> resets to 0
    for _ in range(60):
        st, _ = update_bkt(st, correct=True)
        if st.mastered:
            break
    assert st.mastered
    assert st.consecutive_unmastered == 0


def test_opportunities_increment():
    st = _state(0.15, opportunities=3)
    new_st, _ = update_bkt(st, correct=True)
    assert new_st.opportunities == 4
