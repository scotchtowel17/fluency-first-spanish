"""Speech-layer data contracts (Workstream SL-1, published first).

Pure pydantic schema with NO GPL / audio-library dependency, so BOTH the shippable
app and the (GPL, process-isolated) speech service can import it. The speech CLI
emits a `SpeechAnalysis` as JSON; the main-app adapter parses it back into these
types. Mirrors the existing utterance-fluency fields (methodology 0.1) so the
extractor populates the EXISTING interface rather than forking a parallel one.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class AudioEncoding(str, Enum):
    WAV_PCM16 = "wav_pcm16"
    WEBM_OPUS = "webm_opus"
    FLOAT32 = "float32"


class AudioArtifact(BaseModel):
    """Metadata about a captured recording. By the privacy default we store derived
    features, not raw audio — `path` may be None once `raw_discarded` is True."""

    id: str
    sample_rate: int = Field(..., ge=8000, le=48000)
    channels: int = Field(1, ge=1, le=2)
    duration_s: float = Field(..., ge=0.0)
    encoding: str = AudioEncoding.WAV_PCM16.value
    n_samples: int = Field(0, ge=0)
    path: Optional[str] = None  # None once raw audio is discarded (features-not-audio)
    raw_discarded: bool = False
    captured_at: Optional[datetime] = None


class VADSegment(BaseModel):
    start_s: float
    end_s: float
    is_speech: bool = True


class WordAlign(BaseModel):
    word: str
    start_s: float
    end_s: float
    confidence: float = Field(1.0, ge=0.0, le=1.0)


class Alignment(BaseModel):
    words: List[WordAlign] = Field(default_factory=list)
    overall_confidence: float = Field(1.0, ge=0.0, le=1.0)


class AnnotationDTO(BaseModel):
    """Transport mirror of app.production.fluency.UtteranceAnnotation. The adapter
    reconstructs the real UtteranceAnnotation from this and calls extract_fluency,
    so the speech layer feeds the EXISTING 0.1 interface unchanged."""

    syllable_count: int = 0
    phonation_time_s: float = 0.0
    total_time_s: float = 0.0
    runs: List[int] = Field(default_factory=list)
    silent_pauses: int = 0
    filled_pauses: int = 0
    mid_clause_pauses: int = 0
    end_clause_pauses: int = 0
    repairs: int = 0


class ProsodySummary(BaseModel):
    """F0 contour summary for the pitch-overlay UI + lexical-stress marks."""

    f0_mean_hz: float = 0.0
    f0_min_hz: float = 0.0
    f0_max_hz: float = 0.0
    f0_range_semitones: float = 0.0
    contour_times_s: List[float] = Field(default_factory=list)
    contour_f0_hz: List[float] = Field(default_factory=list)
    stress_mark_times_s: List[float] = Field(default_factory=list)  # syllable-nuclei peaks
    is_monotone: bool = False  # Azure-style 'Monotone' flag (suprasegmental)


class ContrastOutcome(BaseModel):
    """Per phonological-contrast KC outcome (feeds the existing PHONOLOGICAL_CONTRAST KCs)."""

    kc_id: str
    score: float = Field(..., ge=0.0, le=1.0)
    functional_load: str = "high"  # 'high' | 'low' — meaning-changing contrasts first
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    dialect_variant_accepted: bool = False  # True => not penalized (intelligibility, 4.2)


class PronunciationResult(BaseModel):
    """Intelligibility-calibrated pronunciation scores. Phoneme-level scores stay
    None until the Stage-2 benchmark gate passes (feature flag)."""

    utterance_score: float = Field(..., ge=0.0, le=1.0)
    word_scores: List[float] = Field(default_factory=list)
    contrast_outcomes: List[ContrastOutcome] = Field(default_factory=list)
    prosody_score: float = Field(1.0, ge=0.0, le=1.0)
    phoneme_scores: Optional[List[float]] = None  # gated off (Stage 2)
    oracle_used: bool = False  # True only if a commercial oracle key was present


class SpeechAnalysis(BaseModel):
    """The full deterministic-measurement result emitted by the speech pipeline.

    `reliable` is the runtime confidence gate: when False (low ASR confidence,
    OOD/noisy/clipped audio), the feedback layer degrades to encouragement + a
    re-record prompt rather than asserting a specific correction (anti-hallucination).
    """

    artifact: AudioArtifact
    transcript: str = ""
    target_text: Optional[str] = None  # scripted task reference, if any
    alignment: Alignment = Field(default_factory=Alignment)
    annotation: AnnotationDTO = Field(default_factory=AnnotationDTO)
    prosody: ProsodySummary = Field(default_factory=ProsodySummary)
    pronunciation: Optional[PronunciationResult] = None
    asr_confidence: float = Field(1.0, ge=0.0, le=1.0)
    reliable: bool = True
    notes: List[str] = Field(default_factory=list)
