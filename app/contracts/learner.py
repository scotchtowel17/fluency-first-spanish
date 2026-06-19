"""The learner model — the single source of truth about a learner.

It triangulates four independent competence signals (accuracy, fluency,
comprehension, functional can-do) precisely so that NO single proxy can gate
progress (methodology 0.5; adaptive-layer B/D). The dashboard (6.7) renders from
this object; the engine reads and updates it; the eval harness audits it.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Deque, Dict, List, Optional

from pydantic import BaseModel, Field

from .constants import MASTERY_THRESHOLD
from .enums import CEFRLevel, Dialect, Domain, Formality, ProductionOnset, Skill
from .fsrs import FSRSCard
from .kc import BKTParams


class BKTState(BaseModel):
    """Per-KC Bayesian Knowledge Tracing state."""

    kc_id: str
    params: BKTParams = Field(default_factory=BKTParams)
    p_mastery: float = Field(0.0, ge=0.0, le=1.0)
    opportunities: int = 0
    consecutive_unmastered: int = Field(0, description="opportunities since mastered=False (wheel-spin signal)")

    def model_post_init(self, _ctx) -> None:  # noqa: D401
        if self.opportunities == 0 and self.p_mastery == 0.0:
            # seed prior at creation time
            self.p_mastery = self.params.p_init

    @property
    def mastered(self) -> bool:
        return self.p_mastery >= MASTERY_THRESHOLD


class EloState(BaseModel):
    """Joint cold-start ability estimate (Elo; Pelánek 2016; adaptive-layer A).

    `ability` is a global logit; per-skill abilities refine it where we have data.
    Item difficulties live on the items and are updated symmetrically by the engine.
    """

    ability: float = Field(0.0, description="learner ability theta (logits)")
    ability_by_skill: Dict[Skill, float] = Field(default_factory=dict)
    n_updates: int = 0
    n_updates_by_skill: Dict[Skill, int] = Field(default_factory=dict, description="per-skill obs count (per-skill K)")


class FluencyMetrics(BaseModel):
    """Utterance-fluency metrics (Segalowitz; methodology 0.1). These are the
    PRIMARY speaking progress signals; latency is explicitly NOT the KPI."""

    articulation_rate: float = Field(0.0, ge=0.0, description="syllables per second of phonation")
    mean_length_of_run: float = Field(0.0, ge=0.0, description="mean syllables between pauses")
    mid_clause_pause_ratio: float = Field(0.0, ge=0.0, le=1.0, description="worst kind of pause (0.1)")
    silent_pause_ratio: float = Field(0.0, ge=0.0, le=1.0)
    filled_pause_ratio: float = Field(0.0, ge=0.0, le=1.0, description="native fillers raise perceived fluency (4.9)")
    repair_rate: float = Field(0.0, ge=0.0, description="false starts + self-corrections per 100 syllables")
    n_samples: int = 0


class NeedsProfile(BaseModel):
    """Output of needs-analysis onboarding (methodology 0.4). Drives content,
    dialect/register defaults, and seeds the Ideal L2 Self (6.2)."""

    dialect: Dialect = Dialect.LATAM_GENERAL
    formality: Formality = Formality.BOTH
    domains: List[Domain] = Field(default_factory=lambda: [Domain.GENERAL])
    ideal_l2_self: str = Field("", description="the motivating vision (6.2): who they want to talk to, what they want to do")
    production_onset: ProductionOnset = ProductionOnset.EARLY
    target_can_dos: List[str] = Field(default_factory=list, description="prioritized CAN_DO_FUNCTION kc ids")


class PlacementResult(BaseModel):
    """Adaptive placement output (EI + C-test; methodology 0.3)."""

    ei_score: float = Field(0.0, ge=0.0, le=1.0, description="elicited-imitation reconstruction accuracy")
    c_test_score: float = Field(0.0, ge=0.0, le=1.0)
    estimated_cefr: CEFRLevel = CEFRLevel.A1
    initial_ability: float = Field(0.0, description="seed Elo ability from placement")
    measured_at: Optional[datetime] = None


class CanDoStatus(BaseModel):
    kc_id: str
    achieved: bool = False
    evidence: str = Field("", description="measured basis (functional check), NOT self-report (0.3/0.5)")
    last_demonstrated: Optional[datetime] = None


class RollingWindow(BaseModel):
    """Bounded recent-outcome window for the success-rate / divergence signals."""

    maxlen: int = 30
    values: List[float] = Field(default_factory=list)

    def push(self, v: float) -> None:
        self.values.append(v)
        if len(self.values) > self.maxlen:
            self.values = self.values[-self.maxlen :]

    def mean(self) -> Optional[float]:
        return sum(self.values) / len(self.values) if self.values else None


class LearnerModelState(BaseModel):
    """The complete per-learner state (methodology 7.4)."""

    learner_id: str
    created_at: datetime
    updated_at: datetime
    needs: NeedsProfile = Field(default_factory=NeedsProfile)
    placement: Optional[PlacementResult] = None
    elo: EloState = Field(default_factory=EloState)
    bkt: Dict[str, BKTState] = Field(default_factory=dict)
    cards: Dict[str, FSRSCard] = Field(default_factory=dict)
    fluency: FluencyMetrics = Field(default_factory=FluencyMetrics)
    can_dos: Dict[str, CanDoStatus] = Field(default_factory=dict)

    # triangulated signals (0.5): tracked separately so no single proxy gates progress
    input_minutes: float = 0.0
    learning_minutes: float = 0.0  # toward FSI roadmap hours (3.1)
    last_served_difficulty: Optional[float] = None  # for DDA step-cap (adaptive-layer B)
    fluency_accuracy_pairs: List[List[float]] = Field(
        default_factory=list, description="[(articulation_rate, accuracy_snapshot)] on one timeline (divergence guard, 0.5)")
    rolling_accuracy: RollingWindow = Field(default_factory=lambda: RollingWindow(maxlen=30))
    rolling_comprehension: RollingWindow = Field(default_factory=lambda: RollingWindow(maxlen=20))
    new_material_success: RollingWindow = Field(default_factory=lambda: RollingWindow(maxlen=20))
    articulation_rate_history: List[float] = Field(default_factory=list)

    # ---- derived helpers used across workstreams ----
    def mastered_kcs(self) -> set:
        return {kc_id for kc_id, st in self.bkt.items() if st.mastered}

    def ensure_bkt(self, kc_id: str, params: Optional[BKTParams] = None) -> BKTState:
        if kc_id not in self.bkt:
            self.bkt[kc_id] = BKTState(kc_id=kc_id, params=params or BKTParams())
        return self.bkt[kc_id]

    def ensure_card(self, kc_id: str) -> FSRSCard:
        if kc_id not in self.cards:
            self.cards[kc_id] = FSRSCard(kc_id=kc_id)
        return self.cards[kc_id]
