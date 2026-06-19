"""Tests for the corrective-feedback policy engine (WS-D; methodology 4.5)."""
from __future__ import annotations

from app.contracts import CEFRLevel, CFTiming, CFType
from app.production import (
    GRAMMAR_RULES,
    FeedbackDecision,
    close_loop,
    decide_feedback,
    verify_grammar,
)


B1 = CEFRLevel.B1


def _target_form_error():
    # An error on the unit's target form, with a verifiable curated rule + correction.
    return {
        "category": "grammar",
        "rule_id": "ser_estar",
        "target_form": "está",
        "correction": "está",
        "is_target_form": True,
    }


def test_target_form_error_free_production_is_deferred_prompt():
    err = _target_form_error()
    d = decide_feedback(err, phase="free", unit_target_form="estar", is_slip=False, learner_level=B1)
    assert d.cf_type == CFType.PROMPT
    assert d.timing == CFTiming.DEFERRED_DEBRIEF
    assert d.timing != CFTiming.IMMEDIATE
    assert d.requires_reproduction is True
    assert d.reproduction_prompt
    assert d.target_form == "estar"
    assert d.suppressed is False


def test_minor_off_target_error_free_production_is_recast_deferred():
    err = {
        "category": "lexical",
        "target_form": "biblioteca",
        "correction": "biblioteca",
        "is_target_form": False,
    }
    d = decide_feedback(err, phase="free", unit_target_form="estar", is_slip=False, learner_level=B1)
    assert d.cf_type == CFType.RECAST
    assert d.timing == CFTiming.DEFERRED_DEBRIEF
    assert d.requires_reproduction is True
    assert d.reproduction_prompt is not None


def test_controlled_practice_is_immediate():
    err = _target_form_error()
    d = decide_feedback(err, phase="controlled", unit_target_form="estar", is_slip=False, learner_level=B1)
    assert d.timing == CFTiming.IMMEDIATE
    assert d.cf_type in {CFType.PROMPT, CFType.EXPLICIT_CORRECTION}
    assert d.requires_reproduction is True


def test_controlled_practice_off_target_explicit_correction():
    err = {
        "category": "grammar",
        "rule_id": "por_para",
        "target_form": "para",
        "correction": "para",
        "is_target_form": False,
    }
    d = decide_feedback(err, phase="controlled", unit_target_form="estar", is_slip=False, learner_level=B1)
    assert d.timing == CFTiming.IMMEDIATE
    assert d.cf_type == CFType.EXPLICIT_CORRECTION


def test_acceptable_variation_is_none_and_suppressed():
    err = {"category": "grammar", "acceptable": True, "target_form": "vos"}
    d = decide_feedback(err, phase="free", unit_target_form="estar", is_slip=False, learner_level=B1)
    assert d.cf_type == CFType.NONE
    assert d.suppressed is True
    assert d.requires_reproduction is False


def test_dialectal_variation_is_none_and_suppressed():
    err = {"category": "lexical", "dialectal": True, "target_form": "platicar"}
    d = decide_feedback(err, phase="free", unit_target_form="estar", is_slip=False, learner_level=B1)
    assert d.cf_type == CFType.NONE
    assert d.suppressed is True


def test_slip_is_light_prompt_not_explicit_reteach():
    err = {
        "category": "grammar",
        "rule_id": "ser_estar",
        "target_form": "está",
        "correction": "está",
    }
    d = decide_feedback(err, phase="free", unit_target_form="está", is_slip=True, learner_level=B1)
    assert d.cf_type == CFType.PROMPT
    assert d.cf_type != CFType.EXPLICIT_CORRECTION
    assert d.requires_reproduction is True
    # A slip is a light nudge, not a re-teach.
    assert "know this" in d.message.lower() or "quick" in d.message.lower()


def test_pronunciation_not_impairing_is_none():
    err = {
        "category": "pronunciation",
        "target_form": "perro",
        "impairs_intelligibility": False,
    }
    d = decide_feedback(err, phase="free", unit_target_form="perro", is_slip=False, learner_level=B1)
    assert d.cf_type == CFType.NONE
    assert d.suppressed is True
    assert d.requires_reproduction is False


def test_pronunciation_impairing_is_flagged_with_reproduction():
    err = {
        "category": "pronunciation",
        "target_form": "perro",
        "impairs_intelligibility": True,
    }
    d = decide_feedback(err, phase="free", unit_target_form="perro", is_slip=False, learner_level=B1)
    assert d.cf_type == CFType.PROMPT
    assert d.suppressed is False
    assert d.requires_reproduction is True
    assert d.reproduction_prompt is not None


def test_only_one_focused_form():
    # Even though many things could be wrong, the decision targets exactly one form.
    err = _target_form_error()
    d = decide_feedback(err, phase="free", unit_target_form="estar", is_slip=False, learner_level=B1)
    assert isinstance(d.target_form, str)
    # target_form is a single string, not a collection.
    assert not isinstance(d.target_form, (list, tuple, set))


def test_verify_grammar_matches_curated_rule():
    err = {"rule_id": "ser_estar", "correction": "está"}
    assert verify_grammar(err) is True


def test_verify_grammar_downgrades_when_no_rule_matches():
    # Unknown rule, no curated match -> cannot verify -> False.
    err = {"category": "grammar", "description": "weird subjunctive aspectual thing", "correction": "X"}
    assert verify_grammar(err) is False


def test_verify_grammar_false_without_correction():
    err = {"rule_id": "por_para"}  # no concrete correction to assert
    assert verify_grammar(err) is False


def test_unverifiable_grammar_downgrades_to_clarification():
    err = {
        "category": "grammar",
        "description": "some construction we have no curated rule for",
        # no rule_id, no correction
    }
    d = decide_feedback(err, phase="free", unit_target_form="estar", is_slip=False, learner_level=B1)
    assert d.cf_type == CFType.CLARIFICATION_REQUEST
    # We did NOT assert a (hallucinated) correction.
    assert d.cf_type != CFType.EXPLICIT_CORRECTION


def test_close_loop_verifies_reproduction():
    err = _target_form_error()
    d = decide_feedback(err, phase="free", unit_target_form="está", is_slip=False, learner_level=B1)
    # Learner re-produces target -> loop closed.
    assert close_loop(d, "Ahora está bien, gracias") is True
    # Learner does not produce the target form -> loop not closed.
    assert close_loop(d, "no sé") is False


def test_close_loop_accent_insensitive():
    err = _target_form_error()
    d = decide_feedback(err, phase="free", unit_target_form="está", is_slip=False, learner_level=B1)
    assert close_loop(d, "esta bien") is True  # accent-insensitive match


def test_close_loop_false_when_no_reproduction_required():
    suppressed = FeedbackDecision(
        cf_type=CFType.NONE,
        timing=CFTiming.DEFERRED_DEBRIEF,
        message="",
        requires_reproduction=False,
        reproduction_prompt=None,
        target_form=None,
        suppressed=True,
    )
    assert close_loop(suppressed, "anything") is False


def test_grammar_rules_table_present():
    for rid in ("ser_estar", "gender_agreement", "preterite_imperfect", "por_para"):
        assert rid in GRAMMAR_RULES
        assert GRAMMAR_RULES[rid].cue
