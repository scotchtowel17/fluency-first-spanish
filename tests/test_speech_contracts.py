"""SL-1 contract verification: audio/speech schemas validate and round-trip, the
annotation DTO mirrors the existing UtteranceAnnotation interface, and the new
speech EventTypes exist. The existing event schema must stay green (run by the
rest of the suite)."""
from __future__ import annotations

from datetime import datetime, timezone

from app.contracts import (
    Alignment,
    AnnotationDTO,
    AudioArtifact,
    ContrastOutcome,
    Event,
    EventType,
    ProsodySummary,
    PronunciationResult,
    SpeechAnalysis,
    WordAlign,
)
from app.production.fluency import UtteranceAnnotation


def test_audio_artifact_validates_and_round_trips():
    a = AudioArtifact(id="rec1", sample_rate=16000, channels=1, duration_s=3.2,
                      n_samples=51200, path="/tmp/rec1.wav", captured_at=datetime.now(timezone.utc))
    AudioArtifact.model_validate(a.model_dump())
    assert a.raw_discarded is False


def test_speech_analysis_round_trips():
    sa = SpeechAnalysis(
        artifact=AudioArtifact(id="r", sample_rate=16000, duration_s=2.0),
        transcript="quiero un café",
        alignment=Alignment(words=[WordAlign(word="quiero", start_s=0.1, end_s=0.5)], overall_confidence=0.9),
        annotation=AnnotationDTO(syllable_count=6, silent_pauses=1, runs=[3, 3]),
        prosody=ProsodySummary(f0_mean_hz=130.0, f0_range_semitones=4.0),
        pronunciation=PronunciationResult(
            utterance_score=0.82, word_scores=[0.8, 0.85],
            contrast_outcomes=[ContrastOutcome(kc_id="phon.r_tap_trill", score=0.7,
                                               functional_load="high", dialect_variant_accepted=False)],
        ),
        asr_confidence=0.9, reliable=True,
    )
    SpeechAnalysis.model_validate(sa.model_dump())
    assert sa.pronunciation.phoneme_scores is None  # gated off by default


def test_annotation_dto_mirrors_utterance_annotation_fields():
    # the DTO must carry exactly the fields the existing extractor consumes
    dto_fields = set(AnnotationDTO.model_fields.keys())
    ua_fields = {f.name for f in UtteranceAnnotation.__dataclass_fields__.values()}
    assert ua_fields.issubset(dto_fields), ua_fields - dto_fields


def test_speech_event_types_exist():
    for name in ("CONSENT_GIVEN", "RECORDING_CAPTURED", "SPEECH_ANALYZED", "RERECORD",
                 "AUDIO_DISCARDED", "FEEDBACK_DEGRADED", "PHONEME_GATE_BLOCKED"):
        assert hasattr(EventType, name)
    Event(type=EventType.SPEECH_ANALYZED, learner_id="L1", timestamp=datetime.now(timezone.utc),
          payload={"utterance_score": 0.8})
