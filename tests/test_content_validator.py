"""WS-C validator (the guard) — happy-path and correctness tests.

Covered:
- an in-band passage built from top-frequency lemmas validates OK (coverage >= 0.95)
- a generated item promotes to source='llm_validated' & is_servable
- the coverage value is correct on a known passage
- comprehension scoring is a deterministic overlap in [0,1]
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.contracts import COVERAGE_MIN, ItemType
from app.content import (
    ContentGenerator,
    DeterministicProvider,
    build_comprehension_check,
    get_provider,
    score_comprehension,
    validate_and_promote_item,
    validate_text,
)
from app.content.validator import ValidationResult
from app.data.frequency_es import RANK, allowlist_for_max_rank, text_coverage

FIXED_NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_inband_passage_validates_ok():
    # A passage made of very high frequency lemmas.
    text = "El hombre come pan y la mujer ve el agua."
    # known lemmas cover the whole passage at a generous band
    known = {"hombre", "comer", "pan", "mujer", "ver", "agua"}
    res = validate_text(text, known_lemmas=known, max_rank=200)
    assert isinstance(res, ValidationResult)
    assert res.ok is True
    assert res.coverage >= COVERAGE_MIN
    assert res.out_of_band == []


def test_coverage_value_correct_on_known_passage():
    text = "El hombre come pan."
    max_rank = 200
    known: set = set()
    allowed = set(allowlist_for_max_rank(max_rank)) | known
    expected_cov, _ = text_coverage(text, allowed)
    res = validate_text(text, known_lemmas=known, max_rank=max_rank)
    assert res.coverage == pytest.approx(expected_cov)


def test_deterministic_provider_text_is_inband_and_validates():
    provider = DeterministicProvider(known_lemmas=set(), max_rank=50)
    gen = ContentGenerator(provider)
    text = gen.generate_graded_text(known_lemmas=set(), max_rank=50, topic="casa", n_sentences=3)
    res = validate_text(text, known_lemmas=set(), max_rank=50)
    assert res.ok is True
    assert res.coverage >= COVERAGE_MIN
    # generation is deterministic
    text2 = gen.generate_graded_text(known_lemmas=set(), max_rank=50, topic="casa", n_sentences=3)
    assert text == text2


def test_generated_item_promotes_to_servable(curriculum):
    gen = ContentGenerator(DeterministicProvider())
    kc = curriculum.kcs["lex.casa"]  # concrete, rank 96
    item = gen.generate_retrieval_item(kc, known_lemmas=set(), max_rank=200)
    # raw generated item is NOT servable
    assert item.source == "llm_generated"
    assert item.is_servable is False
    # promotion makes it servable
    promoted = validate_and_promote_item(item, known_lemmas=set(), max_rank=200)
    assert promoted is not None
    assert promoted.source == "llm_validated"
    assert promoted.is_servable is True


def test_promotion_returns_new_object_original_untouched(curriculum):
    gen = ContentGenerator(DeterministicProvider())
    kc = curriculum.kcs["lex.casa"]
    item = gen.generate_retrieval_item(kc, known_lemmas=set(), max_rank=200)
    promoted = validate_and_promote_item(item, known_lemmas=set(), max_rank=200)
    assert promoted is not item
    assert item.source == "llm_generated"  # original unchanged


def test_too_easy_is_advisory_not_blocking():
    # Only top stopwords -> coverage 1.0 > COVERAGE_MAX -> advisory, still ok.
    text = "El de que y a en un."
    res = validate_text(text, known_lemmas=set(), max_rank=50)
    assert res.ok is True
    assert any("coverage_above_max_advisory" in r for r in res.reasons)


def test_get_provider_default_is_deterministic():
    # No API key in this env -> deterministic default even with prefer_llm.
    prov = get_provider(prefer_llm=False)
    assert isinstance(prov, DeterministicProvider)
    prov2 = get_provider(prefer_llm=True)  # no key -> falls back
    assert isinstance(prov2, DeterministicProvider)


def test_comprehension_check_builds_and_scores():
    passage = "El hombre come pan y la mujer ve el agua."
    item = build_comprehension_check(passage)
    assert item.item_type == ItemType.COMPREHENSION_CHECK
    # content lemmas, function words excluded
    assert "hombre" in item.expected
    assert "el" not in item.expected
    # perfect answer mentioning all keywords
    answer = " ".join(item.expected)
    assert score_comprehension(item.expected, answer) == pytest.approx(1.0)
    # empty answer -> 0
    assert score_comprehension(item.expected, "") == 0.0
    # partial
    partial = score_comprehension(item.expected, "hombre pan")
    assert 0.0 < partial < 1.0


def test_comprehension_score_uses_lemmas_not_playtime():
    # inflected surface forms still count via lemmatization
    expected = ["comer", "agua"]
    assert score_comprehension(expected, "come agua") == pytest.approx(1.0)
    assert score_comprehension([], "anything") == pytest.approx(1.0)
