"""Workstream C — content & input pipeline (LLM behind a validator guard).

Public API. The validator is the load-bearing, tested component: no unvalidated
LLM content reaches a learner, and difficulty is never set by an LLM self-rating
(methodology 7.3; adaptive-layer D/E).
"""
from __future__ import annotations

from .comprehension import build_comprehension_check, score_comprehension
from .generator import ContentGenerator
from .llm import (
    AdversarialProvider,
    AnthropicProvider,
    DeterministicProvider,
    LLMClient,
    get_provider,
)
from .validator import (
    ValidationResult,
    generate_validated_text,
    validate_and_promote_item,
    validate_text,
)

__all__ = [
    # llm providers
    "LLMClient",
    "DeterministicProvider",
    "AnthropicProvider",
    "AdversarialProvider",
    "get_provider",
    # generator
    "ContentGenerator",
    # validator (the guard)
    "ValidationResult",
    "validate_text",
    "validate_and_promote_item",
    "generate_validated_text",
    # comprehension
    "build_comprehension_check",
    "score_comprehension",
]
