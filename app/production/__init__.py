"""Workstream D — production & feedback loop.

Public API:
  - tasks.build_task / score_production: spontaneous-production task construction
    honoring the CAF trade-off (one dimension per task) and communication-first scoring.
  - fluency.UtteranceAnnotation / extract_fluency / update_running_fluency:
    Segalowitz utterance-fluency metric extraction.
  - feedback.FeedbackDecision / decide_feedback / verify_grammar / close_loop /
    GRAMMAR_RULES: the deterministic corrective-feedback policy engine.
"""
from __future__ import annotations

from .feedback import (
    GRAMMAR_RULES,
    FeedbackDecision,
    GrammarRule,
    close_loop,
    decide_feedback,
    verify_grammar,
)
from .fluency import (
    UtteranceAnnotation,
    extract_fluency,
    update_running_fluency,
)
from .tasks import build_task, score_production

__all__ = [
    # tasks
    "build_task",
    "score_production",
    # fluency
    "UtteranceAnnotation",
    "extract_fluency",
    "update_running_fluency",
    # feedback
    "FeedbackDecision",
    "GrammarRule",
    "GRAMMAR_RULES",
    "decide_feedback",
    "verify_grammar",
    "close_loop",
]
