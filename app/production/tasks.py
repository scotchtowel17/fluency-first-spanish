"""Spontaneous-production task construction (methodology 1.4, 1.7; 4.5/8.1).

Skehan's CAF trade-off: limited attentional resources mean a single task cannot
maximize Complexity, Accuracy, AND Fluency at once. So each task targets exactly
ONE CAF dimension, and the planning/time dials are set accordingly:

  - fluency  -> NO pre-task planning + a TIGHT time limit (time pressure pushes
                automatization, 1.7).
  - accuracy -> pre-task planning ON + a LOOSER time limit (room to monitor form).
  - complexity -> pre-task planning ON + a LOOSE time limit (room to elaborate).

Scoring scores COMMUNICATION first (did the message succeed?), not nativeness
(4.5 / 8.1). At most ONE focused form (the unit target) is surfaced for later
corrective feedback.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from app.contracts import (
    CEFRLevel,
    Cue,
    CueType,
    Direction,
    Item,
    ItemType,
    KnowledgeComponent,
    Skill,
)

# Tunable CAF dials. Fluency tasks apply time pressure with no planning;
# accuracy/complexity tasks grant planning and a looser ceiling.
_FLUENCY_TIME_LIMIT_S = 60
_ACCURACY_PLANNING_S = 60
_ACCURACY_TIME_LIMIT_S = 180
_COMPLEXITY_PLANNING_S = 90
_COMPLEXITY_TIME_LIMIT_S = 240

_VALID_TARGETS = {"fluency", "accuracy", "complexity"}


def _slug(kc_id: str) -> str:
    """Build a valid Item id fragment from a KC id (lowercase, allowed chars)."""
    return kc_id.replace(".", "_")


def build_task(can_do_kc: KnowledgeComponent, caf_target: str) -> Item:
    """Construct a SPONTANEOUS_PRODUCTION Item targeting ONE CAF dimension.

    ``can_do_kc`` supplies the functional goal (a CAN_DO_FUNCTION KC); the task
    asks the learner to perform that function in free speech. ``caf_target`` is
    one of 'fluency' | 'accuracy' | 'complexity' and sets the planning/time dials.
    """
    if caf_target not in _VALID_TARGETS:
        raise ValueError(
            f"caf_target must be one of {sorted(_VALID_TARGETS)}, got {caf_target!r}"
        )

    function_label = can_do_kc.label or can_do_kc.id

    if caf_target == "fluency":
        planning_time_s = 0
        time_limit_s = _FLUENCY_TIME_LIMIT_S
        prompt = (
            f"Speak now, without preparation: {function_label}. "
            "Keep talking — don't stop to fix mistakes; getting the message out fast is the goal."
        )
    elif caf_target == "accuracy":
        planning_time_s = _ACCURACY_PLANNING_S
        time_limit_s = _ACCURACY_TIME_LIMIT_S
        prompt = (
            f"Take a moment to plan, then perform this function carefully: {function_label}. "
            "Focus on getting the forms right."
        )
    else:  # complexity
        planning_time_s = _COMPLEXITY_PLANNING_S
        time_limit_s = _COMPLEXITY_TIME_LIMIT_S
        prompt = (
            f"Plan, then perform this function in an elaborated way: {function_label}. "
            "Use richer language — combine ideas, add detail, and subordinate clauses."
        )

    cue = Cue(
        cue_type=CueType.CONTEXT_SENTENCE,
        content=f"Functional goal: {function_label}",
        is_l1=False,
    )

    item_id = f"item.spont_{_slug(can_do_kc.id)}_{caf_target}"

    return Item(
        id=item_id,
        item_type=ItemType.SPONTANEOUS_PRODUCTION,
        kc_ids=[can_do_kc.id],
        skill=Skill.SPEAKING,
        direction=Direction.PRODUCTIVE,
        prompt=prompt,
        cue=cue,
        expected=[],  # free production: no single accepted answer
        cefr_level=can_do_kc.cefr_level,
        target_form=None,  # the unit's focused form is set by the unit, not the task
        planning_time_s=planning_time_s,
        time_limit_s=time_limit_s,
        source="curated",
        requires_audio=True,
    )


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def score_production(
    transcript: str,
    target_form: Optional[str] = None,
    expected_keywords: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Score a spontaneous-production transcript COMMUNICATION-FIRST (4.5/8.1).

    Returns a dict:
      - communication_score: float in [0,1] — message success, NOT nativeness.
        If ``expected_keywords`` is given, it is the fraction of those content
        keywords present in the transcript (did the intended meaning get across?).
        With no keywords there is no positive evidence, so the score is 0.0 (a
        can-do is credited only on real evidence; never auto-passed).
      - focused_form: str | None — the single form to focus corrective feedback
        on (the unit target). Surfaced only when a target_form was supplied AND
        the learner actually produced relevant output; never more than ONE.
      - met_task: bool — communication_score >= 0.5 on a non-empty transcript.
    """
    expected_keywords = expected_keywords or []
    norm = _normalize(transcript or "")
    is_empty = norm == ""

    if is_empty:
        return {
            "communication_score": 0.0,
            "focused_form": None,
            "met_task": False,
        }

    if expected_keywords:
        hits = 0
        for kw in expected_keywords:
            if _normalize(kw) in norm:
                hits += 1
        communication_score = hits / len(expected_keywords)
    else:
        # No content checklist => no positive evidence the message got across.
        # Do NOT auto-pass: a can-do must be marked achieved only on real evidence
        # (the dashboard presents can-dos as MEASURED, not self-reported). 0.0 here
        # yields met_task=False so nothing is credited without a keyword check.
        communication_score = 0.0

    # At most ONE focused form: the unit target. We surface it (for downstream
    # CF) regardless of whether it was used correctly — the CF policy decides
    # what to do — but only when a target was actually defined for the unit.
    focused_form: Optional[str] = target_form if target_form else None

    met_task = communication_score >= 0.5

    return {
        "communication_score": communication_score,
        "focused_form": focused_form,
        "met_task": met_task,
    }
