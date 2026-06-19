"""Item schema and meaning cues.

An Item is a single deliverable exercise. Design rules baked into validation:
- Productive direction is the default for anything meant for active use (2.3).
- Difficulty is the measurement model's `elo_difficulty`, never an LLM self-rating
  (adaptive-layer D/E). Items carry a `cefr_level` band as a coarse tag only.
- A concrete lexical item should use an IMAGE meaning cue, not an L1 gloss (2.10),
  and never a persistent L1 overlay (8.3) — that is a rendering rule for WS-E.
- Planning time and time limit are the CAF/fluency dials (1.4): planning ON for
  accuracy/complexity tasks, planning OFF + time pressure for fluency/automatization.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, model_validator

from .enums import CEFRLevel, CueType, Direction, ItemType, Skill


class Cue(BaseModel):
    """The meaning prompt shown to elicit production (or the stimulus to comprehend)."""

    cue_type: CueType
    content: str = Field(..., description="text, image ref/uri, or audio ref/uri")
    is_l1: bool = Field(False, description="True if this cue is English (L1). Sparingly! (7.8)")

    @model_validator(mode="after")
    def _l1_flag(self) -> "Cue":
        # Keep the L1 flag honest so WS-E and the audit can enforce 'L1 sparingly'.
        if self.cue_type == CueType.L1_GLOSS and not self.is_l1:
            raise ValueError("L1_GLOSS cue must set is_l1=True")
        if self.cue_type != CueType.L1_GLOSS and self.is_l1:
            raise ValueError("only L1_GLOSS cues may set is_l1=True")
        return self


class Item(BaseModel):
    """A schedulable exercise tied to one or more KCs (via the Q-matrix)."""

    id: str = Field(..., pattern=r"^item\.[a-z0-9_áéíóúñü]+$")
    item_type: ItemType
    kc_ids: List[str] = Field(..., min_length=1, description="KCs this item exercises (mirror in Q-matrix)")
    skill: Skill
    direction: Direction = Direction.PRODUCTIVE
    prompt: str = Field(..., description="instruction / stem shown to the learner")
    cue: Optional[Cue] = None
    expected: List[str] = Field(default_factory=list, description="accepted target responses (may be empty for free production)")
    cefr_level: CEFRLevel = CEFRLevel.A1
    frequency_band: Optional[int] = Field(None, ge=1, description="max Davies rank of content lemmas (coverage band, 2.4/7.3)")
    target_form: Optional[str] = Field(None, description="the one focused form for CF prompts in this unit (4.5)")
    planning_time_s: int = Field(0, ge=0, description="pre-task planning time (Ellis 2005) — 1.4")
    time_limit_s: Optional[int] = Field(None, ge=1, description="response time pressure (automatization) — 1.7")
    elo_difficulty: float = Field(0.0, description="measurement-model difficulty (Elo); set by engine, not LLM")
    source: str = Field("curated", description="'curated' | 'llm_generated' | 'llm_validated'")
    requires_audio: bool = False

    @model_validator(mode="after")
    def _direction_and_source_rules(self) -> "Item":
        # Receptive direction is allowed only where comprehension is the point,
        # or as an explicit first-exposure scaffold (2.2, 2.3).
        receptive_ok = {
            ItemType.RECEPTIVE_RECALL,
            ItemType.COMPREHENSION_CHECK,
            ItemType.MINIMAL_PAIR,
            ItemType.DICTATION,
            ItemType.ELICITED_IMITATION,
            ItemType.C_TEST,
        }
        if self.direction == Direction.RECEPTIVE and self.item_type not in receptive_ok:
            raise ValueError(
                f"{self.id}: receptive direction not allowed for {self.item_type}; "
                "productive-direction default (2.3)"
            )
        # LLM-sourced content must be marked validated before it is servable (WS-C gate).
        if self.source not in {"curated", "llm_generated", "llm_validated"}:
            raise ValueError(f"{self.id}: unknown source '{self.source}'")
        return self

    @property
    def is_servable(self) -> bool:
        """Raw LLM output is NOT servable until the validator promotes it to
        'llm_validated' (adaptive-layer D/E: no unvalidated LLM content to a learner)."""
        return self.source in {"curated", "llm_validated"}
