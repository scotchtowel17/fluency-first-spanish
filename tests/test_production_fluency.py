"""Tests for utterance-fluency extraction and CAF task construction (WS-D)."""
from __future__ import annotations

import math

from app.contracts import (
    CEFRLevel,
    Direction,
    FluencyMetrics,
    ItemType,
    KCType,
    KnowledgeComponent,
    Skill,
)
from app.production import (
    UtteranceAnnotation,
    build_task,
    extract_fluency,
    score_production,
    update_running_fluency,
)


# --------------------------------------------------------------------------
# Fluency extraction
# --------------------------------------------------------------------------
def _reference_annotation() -> UtteranceAnnotation:
    # Hand-computed reference sample.
    #   60 syllables over 30s phonation -> articulation_rate = 2.0 syll/s
    #   runs [10, 8, 6] -> mean_length_of_run = 8.0
    #   pauses: 3 silent + 1 filled = 4 total
    #     mid_clause_pauses = 1 -> mid_clause_pause_ratio = 0.25
    #     silent_pause_ratio = 3/4 = 0.75 ; filled_pause_ratio = 1/4 = 0.25
    #   repairs 3 over 60 syll -> repair_rate = 3/60*100 = 5.0
    return UtteranceAnnotation(
        syllable_count=60,
        phonation_time_s=30.0,
        total_time_s=40.0,
        runs=[10, 8, 6],
        silent_pauses=3,
        filled_pauses=1,
        mid_clause_pauses=1,
        end_clause_pauses=3,
        repairs=3,
    )


def test_extract_fluency_matches_hand_computed():
    m = extract_fluency(_reference_annotation())
    assert math.isclose(m.articulation_rate, 2.0, rel_tol=1e-9)
    assert math.isclose(m.mean_length_of_run, 8.0, rel_tol=1e-9)
    assert math.isclose(m.mid_clause_pause_ratio, 0.25, rel_tol=1e-9)
    assert math.isclose(m.silent_pause_ratio, 0.75, rel_tol=1e-9)
    assert math.isclose(m.filled_pause_ratio, 0.25, rel_tol=1e-9)
    assert math.isclose(m.repair_rate, 5.0, rel_tol=1e-9)
    assert m.n_samples == 1


def test_filled_vs_silent_distinguished():
    m = extract_fluency(_reference_annotation())
    # The two pause kinds are tracked separately and sum to 1.0 of total pauses.
    assert m.filled_pause_ratio != m.silent_pause_ratio
    assert math.isclose(m.filled_pause_ratio + m.silent_pause_ratio, 1.0, rel_tol=1e-9)


def test_extract_fluency_guards_divide_by_zero():
    empty = UtteranceAnnotation()
    m = extract_fluency(empty)
    assert m.articulation_rate == 0.0
    assert m.mean_length_of_run == 0.0
    assert m.mid_clause_pause_ratio == 0.0
    assert m.silent_pause_ratio == 0.0
    assert m.filled_pause_ratio == 0.0
    assert m.repair_rate == 0.0


def test_update_running_fluency_from_empty_adopts_new():
    running = FluencyMetrics()  # n_samples == 0
    new = extract_fluency(_reference_annotation())
    out = update_running_fluency(running, new)
    assert out.n_samples == 1
    assert math.isclose(out.articulation_rate, 2.0, rel_tol=1e-9)


def test_update_running_fluency_running_mean():
    a = extract_fluency(_reference_annotation())  # articulation_rate 2.0, n=1
    b = FluencyMetrics(articulation_rate=4.0, mean_length_of_run=4.0, n_samples=1)
    out = update_running_fluency(a, b)
    assert out.n_samples == 2
    # mean of 2.0 and 4.0 = 3.0
    assert math.isclose(out.articulation_rate, 3.0, rel_tol=1e-9)
    assert math.isclose(out.mean_length_of_run, 6.0, rel_tol=1e-9)  # (8 + 4)/2


def test_update_running_fluency_weighted_by_n():
    a = FluencyMetrics(articulation_rate=2.0, n_samples=3)
    b = FluencyMetrics(articulation_rate=6.0, n_samples=1)
    out = update_running_fluency(a, b)
    assert out.n_samples == 4
    # (2*3 + 6*1)/4 = 3.0
    assert math.isclose(out.articulation_rate, 3.0, rel_tol=1e-9)


# --------------------------------------------------------------------------
# CAF task construction
# --------------------------------------------------------------------------
def _can_do_kc() -> KnowledgeComponent:
    return KnowledgeComponent(
        id="fun.order_food",
        kc_type=KCType.CAN_DO_FUNCTION,
        label="order a meal at a restaurant",
        cefr_level=CEFRLevel.A2,
        skills=[Skill.SPEAKING],
    )


def test_build_task_fluency_no_planning_time_pressure():
    item = build_task(_can_do_kc(), "fluency")
    assert item.item_type == ItemType.SPONTANEOUS_PRODUCTION
    assert item.skill == Skill.SPEAKING
    assert item.direction == Direction.PRODUCTIVE
    assert item.planning_time_s == 0
    assert item.time_limit_s is not None and item.time_limit_s > 0
    assert item.expected == []
    assert item.is_servable  # curated source
    assert item.cefr_level == CEFRLevel.A2


def test_build_task_accuracy_has_planning_and_looser_limit():
    fluency = build_task(_can_do_kc(), "fluency")
    accuracy = build_task(_can_do_kc(), "accuracy")
    assert accuracy.planning_time_s > 0
    # Accuracy gets a looser ceiling than the time-pressured fluency task.
    assert accuracy.time_limit_s > fluency.time_limit_s


def test_build_task_complexity_has_planning():
    item = build_task(_can_do_kc(), "complexity")
    assert item.planning_time_s > 0
    assert item.time_limit_s is not None


def test_build_task_rejects_bad_target():
    try:
        build_task(_can_do_kc(), "nativeness")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_build_task_id_is_valid_and_deterministic():
    a = build_task(_can_do_kc(), "fluency")
    b = build_task(_can_do_kc(), "fluency")
    assert a.id == b.id  # deterministic
    assert a.id.startswith("item.")


# --------------------------------------------------------------------------
# Communication-first scoring
# --------------------------------------------------------------------------
def test_score_production_communication_first_with_keywords():
    res = score_production(
        "Quiero una mesa para dos por favor",
        target_form="quiero",
        expected_keywords=["mesa", "dos", "por favor"],
    )
    assert math.isclose(res["communication_score"], 1.0, rel_tol=1e-9)
    assert res["met_task"] is True
    assert res["focused_form"] == "quiero"


def test_score_production_partial_communication():
    res = score_production(
        "una mesa",
        expected_keywords=["mesa", "dos", "por favor"],
    )
    assert math.isclose(res["communication_score"], 1 / 3, rel_tol=1e-9)
    assert res["met_task"] is False


def test_score_production_empty_transcript():
    res = score_production("", target_form="quiero", expected_keywords=["mesa"])
    assert res["communication_score"] == 0.0
    assert res["met_task"] is False
    assert res["focused_form"] is None


def test_score_production_no_keywords_is_not_auto_passed():
    # With no keyword checklist there is no positive evidence the message got
    # across, so a can-do must NOT be credited (dashboard shows MEASURED competence;
    # adversarial-review finding production-empty-keywords-auto-pass).
    res = score_production("dije algo en español")
    assert res["communication_score"] == 0.0
    assert res["met_task"] is False


def test_score_production_at_most_one_focused_form():
    res = score_production("texto", target_form="estar", expected_keywords=["texto"])
    # focused_form is a single string or None, never a collection.
    assert res["focused_form"] == "estar"
    assert not isinstance(res["focused_form"], (list, tuple, set))
