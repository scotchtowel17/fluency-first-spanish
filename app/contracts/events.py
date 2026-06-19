"""Attempt and Event schemas — the immutable interaction log.

Everything the learner does is logged as an Event; an Attempt is the structured
record of one item response. The evaluation/Goodhart harness (WS-F) replays this
log to compute delayed/transfer learning gain and divergence flags — so this is
the contract that makes 'every policy change evaluable against learning' real
(adaptive-layer D; methodology 0.5).
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .enums import EventType, ItemType, Skill


class Attempt(BaseModel):
    """One scored response to one item."""

    item_id: str
    kc_ids: List[str]
    learner_id: str
    item_type: ItemType
    skill: Skill
    response: str = ""
    correct: bool = False
    score: float = Field(0.0, ge=0.0, le=1.0, description="partial credit in [0,1]; communication-first for free output")
    latency_ms: Optional[int] = Field(None, ge=0)
    planning_time_used_s: float = 0.0
    is_first_exposure: bool = False
    timestamp: datetime

    # populated by the engine after the attempt is processed (for the event log)
    pre_mastery: Optional[float] = None
    post_mastery: Optional[float] = None
    was_slip: bool = Field(False, description="miss on an already-mastered KC (adaptive-layer C)")


class Event(BaseModel):
    """A timestamped, typed log record. `payload` carries type-specific data."""

    type: EventType
    learner_id: str
    timestamp: datetime
    payload: Dict[str, Any] = Field(default_factory=dict)


class EventLog(BaseModel):
    """Ordered event stream for one learner (or a cohort, when merged)."""

    events: List[Event] = Field(default_factory=list)

    def append(self, event: Event) -> None:
        self.events.append(event)

    def of_type(self, t: EventType) -> List[Event]:
        return [e for e in self.events if e.type == t]

    def sorted(self) -> List[Event]:
        return sorted(self.events, key=lambda e: e.timestamp)
