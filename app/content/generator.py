"""Content generator (WS-C) — drives an untrusted provider to produce candidates.

`ContentGenerator` wraps an `LLMClient`. It produces RAW candidates only:
- `generate_graded_text` returns a candidate string (validated separately).
- `generate_retrieval_item` returns an Item with `source='llm_generated'`, which
  is NOT servable until the validator promotes it.

Hard rule (adaptive-layer D/E): generated items must NOT carry an LLM-set
difficulty. `elo_difficulty` is left at 0.0 for the measurement model to fill in.
"""
from __future__ import annotations

from typing import List, Optional, Set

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

from .llm import DeterministicProvider, LLMClient


def _slugify_id(kc_id: str, suffix: str) -> str:
    """Build a valid Item id (pattern ^item\\.[a-z0-9_áéíóúñü]+$) from a KC id."""
    base = kc_id.replace(".", "_")
    raw = f"{base}_{suffix}".lower()
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in "_áéíóúñü")
    return f"item.{cleaned}"


class ContentGenerator:
    """Produces untrusted content via a provider. Never marks output servable;
    never sets difficulty."""

    def __init__(self, provider: Optional[LLMClient] = None):
        self.provider = provider or DeterministicProvider()

    def generate_graded_text(
        self,
        known_lemmas: Optional[Set[str]] = None,
        max_rank: int = 1000,
        topic: str = "general",
        n_sentences: int = 3,
    ) -> str:
        """Return a RAW candidate graded-input text. Must be validated before use."""
        prompt = (
            f"Write {n_sentences} simple Spanish sentences about '{topic}' using only "
            f"the most frequent lemmas (rank <= {max_rank})."
        )
        return self.provider.generate(
            prompt,
            known_lemmas=set(known_lemmas or set()),
            max_rank=max_rank,
            topic=topic,
            n_sentences=n_sentences,
        )

    def generate_retrieval_item(
        self,
        kc: KnowledgeComponent,
        known_lemmas: Optional[Set[str]] = None,
        max_rank: int = 1000,
        skill: Skill = Skill.SPEAKING,
        item_type: ItemType = ItemType.PRODUCTIVE_RECALL,
    ) -> Item:
        """Build a productive-recall Item for `kc`, marked `source='llm_generated'`
        (NOT servable). `elo_difficulty` is left 0.0 — the LLM never rates difficulty.

        The meaning cue follows methodology 2.10: concrete lexemes get an IMAGE cue;
        abstract items fall back to an L1 gloss (used sparingly, 7.8).
        """
        if kc.is_concrete:
            cue = Cue(
                cue_type=CueType.IMAGE,
                content=f"image:{kc.id}",
                is_l1=False,
            )
        else:
            cue = Cue(
                cue_type=CueType.L1_GLOSS,
                content=kc.gloss_en or kc.label,
                is_l1=True,
            )

        # The expected target is the KC's canonical Spanish form (its label).
        expected: List[str] = [kc.label]

        return Item(
            id=_slugify_id(kc.id, item_type.value),
            item_type=item_type,
            kc_ids=[kc.id],
            skill=skill,
            direction=Direction.PRODUCTIVE,
            prompt="Di la palabra en español.",
            cue=cue,
            expected=expected,
            cefr_level=kc.cefr_level if isinstance(kc.cefr_level, CEFRLevel) else CEFRLevel.A1,
            frequency_band=kc.frequency_rank,
            target_form=None,
            planning_time_s=0,
            time_limit_s=None,
            elo_difficulty=0.0,  # measurement model sets this, never the LLM
            source="llm_generated",  # NOT servable until validated
            requires_audio=False,
        )
