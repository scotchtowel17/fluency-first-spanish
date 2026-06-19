"""API request/response view models (the frontend <-> backend contract).

These are deliberately plain JSON-friendly views (strings, not enums) so the
build-free frontend can consume them directly. They depend only on stdlib +
pydantic, never on the engine internals.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ---- onboarding (0.4) ----
class OnboardingRequest(BaseModel):
    dialect: str = Field("latam_general", max_length=40)
    formality: str = Field("both", max_length=20)
    domains: List[str] = Field(default=["general"], max_length=12)
    ideal_l2_self: str = Field("", max_length=1000)
    production_onset: str = Field("early", max_length=20)


class OnboardingResponse(BaseModel):
    learner_id: str


# ---- shared item views ----
class CueView(BaseModel):
    cue_type: str
    content: str
    is_l1: bool = False


class ItemView(BaseModel):
    id: str
    item_type: str
    skill: str
    direction: str
    prompt: str
    cue: Optional[CueView] = None
    frequency_band: Optional[int] = None
    cefr_level: str = "A1"
    planning_time_s: int = 0
    time_limit_s: Optional[int] = None
    target_form: Optional[str] = None
    options: Optional[List[str]] = None  # only for minimal_pair


# ---- placement (0.3) ----
class PlacementResultView(BaseModel):
    ei_score: float
    c_test_score: float
    estimated_cefr: str
    initial_ability: float


class PlacementNextResponse(BaseModel):
    done: bool
    index: int = 0
    total: int = 0
    item: Optional[ItemView] = None
    result: Optional[PlacementResultView] = None


class PlacementRespondRequest(BaseModel):
    item_id: str = Field(..., max_length=128)
    response: str = Field("", max_length=2000)


# ---- session / practice ----
class SessionNextResponse(BaseModel):
    done: bool
    item: Optional[ItemView] = None
    kind: Optional[str] = None  # 'review' | 'new' | 'slip_reprompt'
    reason: Optional[str] = None
    predicted_success: Optional[float] = None
    kc_id: Optional[str] = None


class AttemptRequest(BaseModel):
    item_id: str = Field(..., max_length=128)
    response: str = Field("", max_length=2000)
    latency_ms: Optional[int] = Field(None, ge=0, le=86_400_000)
    planning_time_used_s: float = Field(0.0, ge=0, le=86_400)


class FeedbackView(BaseModel):
    cf_type: str
    timing: str
    message: str
    requires_reproduction: bool = False
    reproduction_prompt: Optional[str] = None
    target_form: Optional[str] = None


class AttemptResponse(BaseModel):
    correct: bool
    score: float
    kc_id: str
    pre_mastery: float
    post_mastery: float
    mastered: bool
    was_slip: bool
    expected_hint: Optional[str] = None
    feedback: Optional[FeedbackView] = None
    events: List[str] = []


# ---- production / speaking ----
class TaskOption(BaseModel):
    kc_id: str
    label: str


class TasksResponse(BaseModel):
    tasks: List[TaskOption]


class ProductionStartRequest(BaseModel):
    can_do_kc: str
    caf_target: str = "fluency"


class ProductionTaskView(BaseModel):
    id: str
    prompt: str
    planning_time_s: int
    time_limit_s: Optional[int]
    target_form: Optional[str] = None


class ProductionStartResponse(BaseModel):
    item: ProductionTaskView


class ProductionSubmitRequest(BaseModel):
    item_id: str = Field(..., max_length=128)
    transcript: str = Field("", max_length=4000)


class FluencyView(BaseModel):
    articulation_rate: float
    mean_length_of_run: float
    mid_clause_pause_ratio: float
    silent_pause_ratio: float
    filled_pause_ratio: float
    repair_rate: float


class ProductionSubmitResponse(BaseModel):
    communication_score: float
    fluency_metrics: FluencyView
    debrief: Optional[FeedbackView] = None


class ReproduceRequest(BaseModel):
    text: str = Field("", max_length=2000)
    target_form: Optional[str] = Field(None, max_length=200)


class ReproduceResponse(BaseModel):
    closed: bool
    message: str


# ---- dashboard / OLM (6.7) ----
class CanDoView(BaseModel):
    kc_id: str
    label: str
    achieved: bool


class KCMasteryView(BaseModel):
    kc_id: str
    label: str
    p_mastery: float
    mastered: bool


class TriangulationView(BaseModel):
    accuracy: float
    comprehension: float


# ---- speech layer ----
class SpeechConsentRequest(BaseModel):
    consented: bool = False
    allow_training: bool = False
    is_minor: bool = False


class SpeechRecordRequest(BaseModel):
    wav_base64: str = Field(..., max_length=8_000_000)  # ~6MB WAV cap
    item_id: Optional[str] = Field(None, max_length=128)
    can_do_kc: Optional[str] = Field(None, max_length=128)
    target_text: Optional[str] = Field(None, max_length=2000)
    dialect: str = Field("latam_general", max_length=40)


class ProsodyView(BaseModel):
    f0_mean_hz: float
    f0_range_semitones: float
    is_monotone: bool
    contour_times_s: List[float]
    contour_f0_hz: List[float]
    stress_mark_times_s: List[float]


class ContrastOutcomeView(BaseModel):
    kc_id: str
    score: float
    functional_load: str
    dialect_variant_accepted: bool
    confidence: float


class PronunciationView(BaseModel):
    utterance_score: float
    prosody_score: float
    word_scores: List[float]
    contrast_outcomes: List[ContrastOutcomeView]
    phoneme_available: bool = False  # gated off (Stage 2)


class SpeechFeedbackResponse(BaseModel):
    reliable: bool
    degraded: bool
    transcript: str
    fluency: "FluencyView"
    prosody: ProsodyView
    pronunciation: Optional[PronunciationView] = None
    debrief: Optional["FeedbackView"] = None
    kc_updates: List[str] = []
    events: List[str] = []
    rerecord_token: Optional[str] = None


class SpeechRerecordRequest(BaseModel):
    wav_base64: str = Field(..., max_length=8_000_000)
    rerecord_token: str = Field(..., max_length=128)
    target_text: Optional[str] = Field(None, max_length=2000)
    dialect: str = Field("latam_general", max_length=40)


class SpeechRerecordResponse(BaseModel):
    closed: bool
    improved: bool
    message: str
    articulation_rate_before: float
    articulation_rate_after: float
    mid_clause_pause_before: float
    mid_clause_pause_after: float


class PhonemeGateResponse(BaseModel):
    unlocked: bool
    reasons: List[str]
    thresholds: dict


class DashboardResponse(BaseModel):
    cefr_estimate: str
    coverage_pct: float
    fluency: FluencyView
    learning_hours: float
    input_hours: float
    can_dos: List[CanDoView]
    kc_mastery: List[KCMasteryView]
    kc_mastered: int
    kc_total: int
    triangulation: TriangulationView
    flags: List[str]
    proximal_goal: str
    distal_goal: str
