"""Privacy controls for the speech layer (SL-6, cross-cutting).

Voice is biometric personal data. Under GDPR Art. 9 it is a "special category"
requiring explicit consent and a heightened lawful basis; recordings of children
fall additionally under COPPA (US) and GDPR-K / Art. 8 (EU), which require
verifiable parental consent and bar using a minor's data for model training.

This module encodes the spec's privacy defaults as deterministic, side-effect-free
helpers so the rest of the pipeline can enforce them uniformly:

  * PROCESS-THEN-DISCARD: by default we extract derived features (fluency/prosody
    measures) and immediately drop the raw waveform. `discard_raw_audio` returns a
    copy of the AudioArtifact with `path=None` and `raw_discarded=True`; the on-disk
    deletion of the file is the caller's responsibility (this stays pure/testable).
  * FEATURES-NOT-AUDIO STORAGE: `RetentionPolicy` defaults `store_raw_audio=False`.
    Raw audio is stored only on an explicit, recorded opt-in (`allow_training` /
    policy opt-in) and NEVER for minors.
  * CONSENT REQUIRED: `require_consent` denies processing without recorded consent.

Encryption expectations (enforced at the transport/storage layer, NOT here):
  * In transit: TLS 1.2+ for all audio/feature uploads (no plaintext audio on the
    wire).
  * At rest: any retained audio or biometric-derived feature store is encrypted
    (e.g. AES-256), access-logged, and subject to the configured retention window.
  * Right-to-erasure (GDPR Art. 17): retained artifacts are keyed by `learner_id`
    so a deletion request can purge both audio and derived features.

Determinism: timestamps are passed in explicitly; nothing here reads the wall
clock or RNG, so privacy decisions are reproducible and auditable.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from app.contracts import AudioArtifact, Event, EventType


class ConsentRecord(BaseModel):
    """A recorded, auditable consent decision for one learner.

    `consented` gates ALL voice processing. `allow_training` is a separate, stricter
    opt-in for retaining/using audio to improve models — it is meaningless (treated
    as False) for minors. `is_minor` triggers the COPPA / GDPR-K restrictions.
    """

    learner_id: str
    consented: bool
    allow_training: bool = False
    is_minor: bool = False
    timestamp: Optional[datetime] = None


class RetentionPolicy(BaseModel):
    """How long, and whether, raw audio may be retained.

    The default is features-not-audio: `store_raw_audio=False`. `retention_days`
    bounds how long ANY retained artifact (audio or biometric feature row) lives
    before scheduled erasure.
    """

    store_raw_audio: bool = False  # DEFAULT: features-not-audio
    retention_days: int = Field(0, ge=0)


class ConsentError(PermissionError):
    """Raised when voice processing is attempted without recorded consent."""


def require_consent(consent: ConsentRecord) -> bool:
    """Return True if processing may proceed; raise ConsentError otherwise.

    Consent is denied unless a record exists AND `consented` is True. We fail
    closed: a missing/None record is treated as no-consent.
    """
    if consent is None or not consent.consented:
        learner = getattr(consent, "learner_id", "<unknown>")
        raise ConsentError(
            f"voice processing denied: no recorded consent for learner {learner!r}"
        )
    return True


def discard_raw_audio(artifact: AudioArtifact) -> AudioArtifact:
    """Return a COPY of `artifact` with the raw audio dropped.

    The copy has `path=None` and `raw_discarded=True` (process-then-discard
    default). Derived metadata (duration, sample rate, etc.) is preserved so the
    pipeline can still reason about the recording. Idempotent: re-discarding an
    already-discarded artifact is a no-op-equivalent copy.
    """
    return artifact.model_copy(update={"path": None, "raw_discarded": True})


def should_store_audio(policy: RetentionPolicy, consent: ConsentRecord) -> bool:
    """Whether raw audio may be retained for this learner.

    False unless EVERY condition holds: consent given, the policy explicitly opts
    in to storing raw audio, and a positive retention window is set. Minors are
    NEVER stored regardless of policy (COPPA / GDPR-K), and storage additionally
    requires the training opt-in so a bare processing consent never implies
    retention.
    """
    if consent is None or not consent.consented:
        return False
    if consent.is_minor:
        return False  # never retain minors' audio
    if not policy.store_raw_audio:
        return False
    if policy.retention_days <= 0:
        return False
    return bool(consent.allow_training)


def may_train_on(consent: ConsentRecord) -> bool:
    """Whether this learner's audio/features may be used for model training.

    Requires consent + explicit training opt-in, and is ALWAYS False for minors.
    """
    if consent is None or not consent.consented:
        return False
    if consent.is_minor:
        return False  # never train on minors
    return bool(consent.allow_training)


def make_event(
    event_type: EventType,
    learner_id: str,
    timestamp: datetime,
    **payload,
) -> Event:
    """Build a privacy Event (CONSENT_GIVEN / AUDIO_DISCARDED).

    Timestamp is passed in explicitly (no wall-clock read) so the event log stays
    deterministic and replayable.
    """
    return Event(
        type=event_type,
        learner_id=learner_id,
        timestamp=timestamp,
        payload=dict(payload),
    )


def consent_event(consent: ConsentRecord, timestamp: datetime) -> Event:
    """Convenience: a CONSENT_GIVEN event mirroring a ConsentRecord."""
    return make_event(
        EventType.CONSENT_GIVEN,
        consent.learner_id,
        timestamp,
        consented=consent.consented,
        allow_training=consent.allow_training,
        is_minor=consent.is_minor,
    )


def audio_discarded_event(
    artifact: AudioArtifact, learner_id: str, timestamp: datetime
) -> Event:
    """Convenience: an AUDIO_DISCARDED event for a process-then-discard artifact."""
    return make_event(
        EventType.AUDIO_DISCARDED,
        learner_id,
        timestamp,
        artifact_id=artifact.id,
        raw_discarded=True,
    )
