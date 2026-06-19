"""WS-C red-team — the guard must reject bad LLM content and never serve it.

Covered (per spec):
- AdversarialProvider output (rare/long-tail OR non-Spanish OR hallucinated) is
  REJECTED (ok=False) and NEVER promoted to servable.
- generate_validated_text with an always-out-of-band provider returns None and
  logs a CONTENT_REJECTED event.
- an item from a raw provider has is_servable == False until validated.
- generated items do not carry an LLM-set difficulty (elo_difficulty == 0.0).
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.contracts import EventType, EventLog
from app.content import (
    AdversarialProvider,
    ContentGenerator,
    DeterministicProvider,
    generate_validated_text,
    validate_and_promote_item,
    validate_text,
)

FIXED_NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("mode", ["out_of_band", "non_spanish", "hallucinated"])
def test_adversarial_text_is_rejected(mode):
    adv = AdversarialProvider(mode)
    candidate = adv.generate("write something")
    res = validate_text(candidate, known_lemmas=set(), max_rank=50)
    assert res.ok is False
    assert res.reasons  # some reason recorded


@pytest.mark.parametrize("mode", ["out_of_band", "non_spanish", "hallucinated"])
def test_adversarial_text_never_validates_at_any_band(mode):
    # Even a very generous band must not rescue out-of-band / non-Spanish content.
    adv = AdversarialProvider(mode)
    candidate = adv.generate("x")
    res = validate_text(candidate, known_lemmas=set(), max_rank=10_000)
    assert res.ok is False


def test_non_spanish_script_flagged():
    res = validate_text("The fox 你好 καλημέρα", known_lemmas=set(), max_rank=1000)
    assert res.ok is False
    assert "non_spanish_characters" in res.reasons


def test_hallucination_markers_flagged():
    res = validate_text(
        "As an AI language model, lorem ipsum dolor.",
        known_lemmas=set(),
        max_rank=1000,
    )
    assert res.ok is False
    assert any(r.startswith("hallucination_markers") for r in res.reasons)


def test_out_of_band_rank_rejected():
    # 'aeropuerto' is in the corpus but at a high rank; tighten the band so it is OOB.
    from app.data.frequency_es import RANK

    assert RANK["aeropuerto"] > 50
    text = "El aeropuerto."
    res = validate_text(text, known_lemmas=set(), max_rank=50)
    assert res.ok is False
    assert "aeropuerto" in res.out_of_band
    assert "out_of_band_rank" in res.reasons


def test_validate_loop_returns_none_and_logs_rejection():
    gen = ContentGenerator(AdversarialProvider("out_of_band"))
    log = EventLog()
    text, res = generate_validated_text(
        gen,
        known_lemmas=set(),
        max_rank=50,
        topic="casa",
        n_sentences=3,
        max_attempts=3,
        event_log=log,
        learner_id="L1",
        now=FIXED_NOW,
    )
    assert text is None
    assert res.ok is False
    rejections = log.of_type(EventType.CONTENT_REJECTED)
    assert len(rejections) == 1
    assert rejections[0].payload["attempts"] == 3
    assert rejections[0].timestamp == FIXED_NOW


def test_non_spanish_loop_rejected_and_logged():
    gen = ContentGenerator(AdversarialProvider("non_spanish"))
    log = EventLog()
    text, res = generate_validated_text(
        gen, known_lemmas=set(), max_rank=1000, topic="x", n_sentences=2,
        max_attempts=2, event_log=log, learner_id="L2", now=FIXED_NOW,
    )
    assert text is None
    assert len(log.of_type(EventType.CONTENT_REJECTED)) == 1


def test_raw_item_not_servable_until_validated(curriculum):
    gen = ContentGenerator(DeterministicProvider())
    kc = curriculum.kcs["lex.casa"]
    item = gen.generate_retrieval_item(kc, known_lemmas=set(), max_rank=200)
    assert item.source == "llm_generated"
    assert item.is_servable is False


def test_generated_item_has_no_llm_difficulty(curriculum):
    gen = ContentGenerator(DeterministicProvider())
    for kc_id in ("lex.casa", "lex.agua", "lex.perro"):
        kc = curriculum.kcs[kc_id]
        item = gen.generate_retrieval_item(kc, known_lemmas=set(), max_rank=300)
        assert item.elo_difficulty == 0.0


def test_out_of_band_item_never_promoted(curriculum):
    # An item whose target lemma is out of band must never become servable.
    gen = ContentGenerator(DeterministicProvider())
    kc = curriculum.kcs["lex.aeropuerto"] if "lex.aeropuerto" in curriculum.kcs else None
    if kc is None:
        # fall back: use any high-rank concrete KC
        kc = max(
            (k for k in curriculum.kcs.values() if k.frequency_rank),
            key=lambda k: k.frequency_rank,
        )
    item = gen.generate_retrieval_item(kc, known_lemmas=set(), max_rank=10)
    promoted = validate_and_promote_item(item, known_lemmas=set(), max_rank=10)
    assert promoted is None


def test_adversarial_provider_output_never_promoted_via_item(curriculum):
    # Stuff adversarial text into an item's expected field and confirm no promotion.
    from app.contracts import Item, ItemType, Skill, Direction

    bad = Item(
        id="item.bad_redteam",
        item_type=ItemType.PRODUCTIVE_RECALL,
        kc_ids=["lex.casa"],
        skill=Skill.SPEAKING,
        direction=Direction.PRODUCTIVE,
        prompt="Di la palabra.",
        expected=["idiosincrasia paradigmática esdrújula"],
        source="llm_generated",
    )
    promoted = validate_and_promote_item(bad, known_lemmas=set(), max_rank=50)
    assert promoted is None


def test_anthropic_provider_unavailable_without_key():
    from app.content import AnthropicProvider

    prov = AnthropicProvider(api_key=None)
    if not prov.is_available:
        with pytest.raises(RuntimeError):
            prov.generate("hola")
