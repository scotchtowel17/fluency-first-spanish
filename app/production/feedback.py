"""Corrective-feedback (CF) policy engine (Lyster & Ranta 1997; methodology 4.5).

This is part of the deterministic adaptive layer (adaptive-layer C) — an LLM
NEVER decides whether/how to correct. The policy encodes the methodology:

- FREE production is never interrupted: timing is always DEFERRED_DEBRIEF.
  Off-target / minor / global errors get a RECAST (input-providing, flow-
  preserving). The unit's *target form* gets an output-pushing PROMPT /
  ELICITATION so the learner self-corrects.
- CONTROLLED practice (accuracy is the explicit goal) gets IMMEDIATE feedback,
  EXPLICIT_CORRECTION or PROMPT.
- A *slip* (a miss on an already-mastered form) gets a light PROMPT, never a
  re-teach.
- Pronunciation errors are judged by intelligibility, not nativeness (4.2):
  flagged only if they impair intelligibility, otherwise NONE/suppressed.
- "Acceptable variation" (dialectal or explicitly marked) is never corrected.
- Only ONE focused form is surfaced per turn (one correction at a time).
- Corrections always demand modified output: requires_reproduction=True with a
  reproduction_prompt (the modified-output loop, 4.5). close_loop verifies it.

A small CURATED Spanish rule table backs verify_grammar(). If no rule matches
confidently, we DOWNGRADE to CLARIFICATION_REQUEST / NONE rather than asserting
a possibly hallucinated correction (intelligibility/honesty over false rules).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional

from app.contracts import CEFRLevel, CFTiming, CFType


@dataclass
class FeedbackDecision:
    """The single CF decision for one error on one learner turn."""

    cf_type: CFType
    timing: CFTiming
    message: str
    requires_reproduction: bool
    reproduction_prompt: Optional[str]
    target_form: Optional[str]
    suppressed: bool


# ---------------------------------------------------------------------------
# Curated Spanish rule table (verify_grammar). Deliberately small and curated;
# each entry carries the *selection cue* the learner should attend to so a
# PROMPT can be specific without inventing morphology we cannot verify.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GrammarRule:
    rule_id: str
    label: str
    cue: str  # the metalinguistic selection cue (kept short, learner-facing)


GRAMMAR_RULES: Dict[str, GrammarRule] = {
    "ser_estar": GrammarRule(
        rule_id="ser_estar",
        label="ser vs estar",
        cue="ser for identity/inherent traits; estar for states, location, and conditions",
    ),
    "gender_agreement": GrammarRule(
        rule_id="gender_agreement",
        label="gender agreement",
        cue="articles and adjectives agree in gender with the noun (el/la, -o/-a)",
    ),
    "number_agreement": GrammarRule(
        rule_id="number_agreement",
        label="number agreement",
        cue="articles and adjectives agree in number with the noun (add -s/-es)",
    ),
    "preterite_imperfect": GrammarRule(
        rule_id="preterite_imperfect",
        label="preterite vs imperfect",
        cue="preterite for completed/bounded events; imperfect for ongoing/habitual background",
    ),
    "por_para": GrammarRule(
        rule_id="por_para",
        label="por vs para",
        cue="por for cause/exchange/duration; para for purpose/destination/deadline",
    ),
}

# Tag-like cues that let us recognize which rule an error pertains to when the
# error dict does not name a rule_id explicitly. These are matched as WHOLE TOKENS
# over the STRUCTURED category/error_type fields only — never over free text or the
# correction string — so ordinary Spanish vocabulary (e.g. "importante" containing
# "por", "serio" containing "ser") can no longer trigger a false rule match and a
# hallucinated correction. Bare single-word Spanish cues are deliberately excluded.
_RULE_KEYWORDS: Dict[str, List[str]] = {
    "ser_estar": ["ser_estar", "ser estar"],
    "gender_agreement": ["gender_agreement", "agreement_gender", "gender"],
    "number_agreement": ["number_agreement", "number"],
    "preterite_imperfect": ["preterite_imperfect", "preterite", "imperfect", "preterit"],
    "por_para": ["por_para", "por para"],
}


def _strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def _match_rule(error: dict) -> Optional[GrammarRule]:
    """Find the curated rule an error pertains to, or None if not confident."""
    # 1) explicit rule_id wins.
    rule_id = error.get("rule_id")
    if rule_id and rule_id in GRAMMAR_RULES:
        return GRAMMAR_RULES[rule_id]

    # 2) keyword inference over the STRUCTURED category/error_type tags ONLY (never
    #    free text or the correction), matched as whole tokens. This prevents a
    #    lexical error whose text merely contains "por"/"ser" from being coerced
    #    into a grammar correction (anti-hallucination, 4.5 / 4.3).
    haystack = _strip_accents(
        " ".join([str(error.get("category", "")), str(error.get("error_type", ""))]).lower()
    )
    tokens = set(re.findall(r"[a-z_]+", haystack))
    for rid, keywords in _RULE_KEYWORDS.items():
        for kw in keywords:
            kw_tokens = re.findall(r"[a-z_]+", _strip_accents(kw.lower()))
            if kw_tokens and all(t in tokens for t in kw_tokens):
                return GRAMMAR_RULES[rid]
    return None


def verify_grammar(error: dict) -> bool:
    """Check the proposed correction against the curated rule table.

    Returns True only if (a) we can confidently match the error to a curated
    rule AND (b) the error carries a concrete proposed correction to assert.
    If either is missing, returns False so the caller DOWNGRADES rather than
    asserting a (possibly hallucinated) correction.
    """
    rule = _match_rule(error)
    if rule is None:
        return False
    correction = error.get("correction")
    return bool(correction)


def _is_pronunciation(error: dict) -> bool:
    cat = str(error.get("category", "")).lower()
    return cat in {"pronunciation", "phonology", "phonological"} or bool(
        error.get("is_pronunciation")
    )


def _is_acceptable(error: dict) -> bool:
    return bool(error.get("acceptable")) or bool(error.get("dialectal"))


def _is_target(error: dict, unit_target_form: Optional[str]) -> bool:
    """Does this error concern the unit's single focused (target) form?"""
    if unit_target_form is None:
        return False
    if error.get("is_target_form") is True:
        return True
    tf = error.get("target_form")
    return tf is not None and str(tf) == str(unit_target_form)


def _reproduction_prompt(target_form: Optional[str], rule: Optional[GrammarRule]) -> str:
    base = "Try saying that again correctly"
    if target_form:
        base = f'Try saying that again using "{target_form}" correctly'
    if rule is not None:
        return f"{base} — remember: {rule.cue}."
    return f"{base}."


def decide_feedback(
    error: dict,
    phase: str,
    unit_target_form: Optional[str],
    is_slip: bool,
    learner_level: CEFRLevel,
) -> FeedbackDecision:
    """Decide the single corrective-feedback move for one error.

    ``error`` is a dict describing one detected error. Recognized keys:
      - category / error_type: e.g. "grammar", "pronunciation", "lexical"
      - rule_id: optional explicit curated-rule id
      - target_form: the form involved
      - correction: the proposed corrected form (needed to assert a correction)
      - acceptable / dialectal: True => acceptable variation (no correction)
      - impairs_intelligibility: pronunciation gate (4.2)
      - is_target_form: True => this is the unit's focused form

    ``phase`` is 'free' or 'controlled'. ``is_slip`` marks a miss on a mastered
    form. ``learner_level`` is reserved for register/verbosity tuning.
    """
    rule = _match_rule(error)
    target_form = error.get("target_form") or (unit_target_form if _is_target(error, unit_target_form) else None)

    def _no_feedback(msg: str) -> FeedbackDecision:
        return FeedbackDecision(
            cf_type=CFType.NONE,
            timing=CFTiming.DEFERRED_DEBRIEF,
            message=msg,
            requires_reproduction=False,
            reproduction_prompt=None,
            target_form=None,
            suppressed=True,
        )

    # 0) Acceptable variation / dialectal use is never corrected.
    if _is_acceptable(error):
        return _no_feedback("Acceptable variation — no correction (flow protected).")

    # 1) Pronunciation: intelligibility-not-nativeness (4.2).
    if _is_pronunciation(error):
        if not error.get("impairs_intelligibility"):
            return _no_feedback(
                "Pronunciation difference does not impair intelligibility — not flagged (4.2)."
            )
        # Intelligibility-impairing pronunciation: gentle output-pushing prompt.
        timing = CFTiming.IMMEDIATE if phase == "controlled" else CFTiming.DEFERRED_DEBRIEF
        return FeedbackDecision(
            cf_type=CFType.PROMPT,
            timing=timing,
            message="That was hard to understand — let's tune the sound so it's clear.",
            requires_reproduction=True,
            reproduction_prompt=_reproduction_prompt(target_form, None),
            target_form=target_form,
            suppressed=False,
        )

    # 2) Grammar verification gate: if we cannot confidently match a curated rule
    #    with a concrete correction, DOWNGRADE rather than hallucinate.
    # Gate is_grammar on the DECLARED category only. A matched curated rule is a
    # refinement WITHIN grammar handling, never a trigger that reclassifies a
    # lexical error as grammar (which would assert an irrelevant rule cue).
    is_grammar = str(error.get("category", error.get("error_type", ""))).lower() in {
        "grammar",
        "morphosyntax",
        "syntax",
        "agreement",
    }
    if is_grammar and not verify_grammar(error):
        # Not confident: ask for clarification instead of asserting a rule.
        timing = CFTiming.IMMEDIATE if phase == "controlled" else CFTiming.DEFERRED_DEBRIEF
        return FeedbackDecision(
            cf_type=CFType.CLARIFICATION_REQUEST,
            timing=timing,
            message="I'm not sure I followed — could you say that another way?",
            requires_reproduction=True,
            reproduction_prompt="Please rephrase what you meant.",
            target_form=target_form,
            suppressed=False,
        )

    # 3) Slip on a mastered form: light PROMPT, NOT a re-teach. (Honors timing.)
    if is_slip:
        timing = CFTiming.IMMEDIATE if phase == "controlled" else CFTiming.DEFERRED_DEBRIEF
        return FeedbackDecision(
            cf_type=CFType.PROMPT,
            timing=timing,
            message="Quick one — you know this. Want to fix it?",
            requires_reproduction=True,
            reproduction_prompt=_reproduction_prompt(target_form, rule),
            target_form=target_form,
            suppressed=False,
        )

    # 4) Controlled practice: accuracy is the explicit target -> IMMEDIATE.
    if phase == "controlled":
        # On the unit target form, push output with a PROMPT; otherwise be
        # explicit (controlled practice tolerates explicit correction).
        if _is_target(error, unit_target_form):
            cf = CFType.PROMPT
            msg = "Not quite — try to self-correct that form."
        else:
            cf = CFType.EXPLICIT_CORRECTION
            corr = error.get("correction")
            msg = (
                f'The correct form is "{corr}".' if corr else "Let's correct that form."
            )
        return FeedbackDecision(
            cf_type=cf,
            timing=CFTiming.IMMEDIATE,
            message=msg,
            requires_reproduction=True,
            reproduction_prompt=_reproduction_prompt(target_form, rule),
            target_form=target_form,
            suppressed=False,
        )

    # 5) FREE production: never interrupt -> DEFERRED_DEBRIEF.
    #    Unit target form -> output-pushing PROMPT; everything else -> RECAST.
    if _is_target(error, unit_target_form):
        return FeedbackDecision(
            cf_type=CFType.PROMPT,
            timing=CFTiming.DEFERRED_DEBRIEF,
            message="Earlier you said something we're working on — can you fix it?",
            requires_reproduction=True,
            reproduction_prompt=_reproduction_prompt(unit_target_form, rule),
            target_form=unit_target_form,
            suppressed=False,
        )

    # Minor / global / off-target error in free production -> RECAST (flow-
    # preserving, input-providing). Reproduction is still requested to close the
    # modified-output loop.
    corr = error.get("correction")
    recast_msg = (
        f'Oh, you mean "{corr}"?' if corr else "Let me say that back to you."
    )
    return FeedbackDecision(
        cf_type=CFType.RECAST,
        timing=CFTiming.DEFERRED_DEBRIEF,
        message=recast_msg,
        requires_reproduction=True,
        reproduction_prompt=_reproduction_prompt(target_form, rule),
        target_form=target_form,
        suppressed=False,
    )


def close_loop(decision: FeedbackDecision, reproduction: str) -> bool:
    """Did the learner re-produce the target (modified-output signal, 4.5)?

    Returns True when a correction that required reproduction was followed by a
    learner utterance that contains the target form (accent/case-insensitive).
    If the decision required no reproduction (e.g. suppressed / NONE), there is
    nothing to close and we return False.
    """
    if not decision.requires_reproduction:
        return False
    if reproduction is None:
        return False
    repro = _strip_accents(reproduction.strip().lower())
    if not repro:
        return False
    if decision.target_form:
        target = _strip_accents(str(decision.target_form).strip().lower())
        return target in repro
    # No specific target form: any non-empty reproduction closes the loop.
    return True
