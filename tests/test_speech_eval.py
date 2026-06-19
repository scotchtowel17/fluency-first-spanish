"""SL-6 tests: privacy controls + evaluation harness / benchmark gate.

Deterministic: metrics on known arrays, the phoneme gate blocks/unlocks at the
threshold boundary, dialect FP is near-zero on all-accepted outcomes, and the
fixture smoke harness recovers the known syllable counts. Privacy helpers enforce
consent, process-then-discard, and the minor/opt-in storage rules.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.contracts import AudioArtifact, ContrastOutcome, EventType  # noqa: E402
from speech import eval as speech_eval  # noqa: E402
from speech import privacy  # noqa: E402

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Metrics: pcc / spearman / mse on known arrays.
# --------------------------------------------------------------------------- #
def test_pcc_identical_is_one():
    a = [0.1, 0.4, 0.5, 0.9, 1.0]
    assert speech_eval.pcc(a, a) == pytest.approx(1.0)


def test_pcc_perfect_anticorrelation_is_minus_one():
    a = [1.0, 2.0, 3.0, 4.0]
    b = [4.0, 3.0, 2.0, 1.0]
    assert speech_eval.pcc(a, b) == pytest.approx(-1.0)


def test_pcc_constant_input_is_zero_not_nan():
    # zero variance => undefined correlation; we return 0.0 (numeric, not NaN).
    val = speech_eval.pcc([0.5, 0.5, 0.5], [0.1, 0.2, 0.3])
    assert val == 0.0


def test_mse_identical_is_zero():
    a = [0.2, 0.7, 0.9]
    assert speech_eval.mse(a, a) == 0.0


def test_mse_known_value():
    # errors 1,1,1 => mean squared error 1.0
    assert speech_eval.mse([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]) == pytest.approx(1.0)


def test_spearman_monotone_nonlinear_is_one():
    # PCC would be < 1 on this convex relation, but rank order is preserved.
    pred = [1.0, 2.0, 3.0, 4.0, 5.0]
    label = [1.0, 4.0, 9.0, 16.0, 25.0]
    assert speech_eval.spearman(pred, label) == pytest.approx(1.0)
    assert speech_eval.pcc(pred, label) < 1.0  # PCC overstates / understates here


def test_spearman_handles_ties():
    pred = [1.0, 1.0, 2.0, 3.0]
    label = [1.0, 1.0, 2.0, 3.0]
    assert speech_eval.spearman(pred, label) == pytest.approx(1.0)


def test_metrics_length_mismatch_raises():
    with pytest.raises(ValueError):
        speech_eval.pcc([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        speech_eval.mse([1.0, 2.0], [1.0])


def test_all_metrics_keys():
    m = speech_eval.all_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert set(m) == {"pcc", "spearman", "mse"}
    assert m["pcc"] == pytest.approx(1.0)
    assert m["mse"] == 0.0


# --------------------------------------------------------------------------- #
# Dialect false-positive rate.
# --------------------------------------------------------------------------- #
def _outcome(kc_id, score, accepted):
    return ContrastOutcome(
        kc_id=kc_id, score=score, functional_load="high",
        confidence=1.0, dialect_variant_accepted=accepted,
    )


def test_dialect_fp_near_zero_when_all_accepted_score_high():
    outcomes = [_outcome(f"kc{i}", 0.95, accepted=True) for i in range(10)]
    assert speech_eval.dialect_false_positive_rate(outcomes) == pytest.approx(0.0)


def test_dialect_fp_counts_only_accepted_variants_scored_as_errors():
    outcomes = [
        _outcome("a", 0.2, accepted=True),   # accepted but low => false positive
        _outcome("b", 0.9, accepted=True),   # accepted, fine
        _outcome("c", 0.1, accepted=False),  # a real error, not counted
        _outcome("d", 0.9, accepted=True),   # accepted, fine
    ]
    # 1 of 3 accepted-variant items wrongly scored low.
    assert speech_eval.dialect_false_positive_rate(outcomes) == pytest.approx(1 / 3)


def test_dialect_fp_empty_or_no_accepted_is_zero():
    assert speech_eval.dialect_false_positive_rate([]) == 0.0
    assert speech_eval.dialect_false_positive_rate(
        [_outcome("x", 0.1, accepted=False)]
    ) == 0.0


# --------------------------------------------------------------------------- #
# BenchmarkGate: blocks below threshold, unlocks above, blocks with no labels.
# --------------------------------------------------------------------------- #
def test_gate_blocks_with_no_spanish_labels():
    gate = speech_eval.BenchmarkGate()
    assert gate.phoneme_unlocked({}) is False
    assert "withheld" in gate.block_reason({}).lower()


def test_gate_blocks_when_metrics_below_threshold():
    gate = speech_eval.BenchmarkGate()
    metrics = {"phoneme_pcc": 0.5, "utterance_pcc": 0.65, "dialect_fp": 0.05}
    assert gate.phoneme_unlocked(metrics) is False
    reason = gate.block_reason(metrics)
    assert "phoneme PCC" in reason


def test_gate_unlocks_when_all_metrics_above_threshold():
    gate = speech_eval.BenchmarkGate()
    metrics = {"phoneme_pcc": 0.72, "utterance_pcc": 0.81, "dialect_fp": 0.01}
    assert gate.phoneme_unlocked(metrics) is True


def test_gate_boundary_inclusive():
    gate = speech_eval.BenchmarkGate()
    metrics = {"phoneme_pcc": 0.6, "utterance_pcc": 0.7, "dialect_fp": 0.02}
    assert gate.phoneme_unlocked(metrics) is True


def test_gate_blocks_on_high_dialect_fp_even_if_pcc_good():
    gate = speech_eval.BenchmarkGate()
    metrics = {"phoneme_pcc": 0.9, "utterance_pcc": 0.9, "dialect_fp": 0.10}
    assert gate.phoneme_unlocked(metrics) is False
    assert "dialect FP" in gate.block_reason(metrics)


def test_gate_missing_dialect_fp_treated_as_worst_case():
    gate = speech_eval.BenchmarkGate()
    metrics = {"phoneme_pcc": 0.9, "utterance_pcc": 0.9}  # no fairness evidence
    assert gate.phoneme_unlocked(metrics) is False


def test_gate_custom_thresholds():
    gate = speech_eval.BenchmarkGate(phoneme_pcc_min=0.8, utterance_pcc_min=0.85,
                                     max_dialect_fp=0.0)
    assert gate.phoneme_unlocked(
        {"phoneme_pcc": 0.72, "utterance_pcc": 0.81, "dialect_fp": 0.0}
    ) is False
    assert gate.phoneme_unlocked(
        {"phoneme_pcc": 0.81, "utterance_pcc": 0.86, "dialect_fp": 0.0}
    ) is True


# --------------------------------------------------------------------------- #
# Fixture smoke harness: recovers known syllable counts.
# --------------------------------------------------------------------------- #
def test_run_fluency_fixtures_recovers_syllable_counts():
    results = speech_eval.run_fluency_fixtures()
    labels = {r["label"] for r in results}
    assert labels == {"fluent", "disfluent", "single_run"}
    for r in results:
        # The de Jong extractor should recover the by-construction syllable count
        # exactly (or within a 1-syllable boundary tolerance) on clean synthetic audio.
        assert r["syllable_abs_error"] <= 1, r
        assert r["extracted_syllable_count"] > 0


def test_run_fluency_fixtures_single_run_has_no_pauses():
    results = {r["label"]: r for r in speech_eval.run_fluency_fixtures()}
    single = results["single_run"]
    assert single["true_silent_pauses"] == 0
    assert single["extracted_silent_pauses"] == 0


# --------------------------------------------------------------------------- #
# Privacy: consent gating.
# --------------------------------------------------------------------------- #
def test_require_consent_passes_when_consented():
    c = privacy.ConsentRecord(learner_id="L1", consented=True, timestamp=NOW)
    assert privacy.require_consent(c) is True


def test_require_consent_denies_without_consent():
    c = privacy.ConsentRecord(learner_id="L1", consented=False, timestamp=NOW)
    with pytest.raises(privacy.ConsentError):
        privacy.require_consent(c)


def test_require_consent_fails_closed_on_none():
    with pytest.raises(privacy.ConsentError):
        privacy.require_consent(None)


# --------------------------------------------------------------------------- #
# Privacy: process-then-discard.
# --------------------------------------------------------------------------- #
def _artifact(path="/tmp/rec.wav"):
    return AudioArtifact(
        id="rec1", sample_rate=16000, channels=1, duration_s=2.0,
        n_samples=32000, path=path, raw_discarded=False, captured_at=NOW,
    )


def test_discard_raw_audio_returns_copy_with_path_none():
    art = _artifact()
    discarded = privacy.discard_raw_audio(art)
    assert discarded.path is None
    assert discarded.raw_discarded is True
    # original is untouched (returns a copy, no mutation)
    assert art.path == "/tmp/rec.wav"
    assert art.raw_discarded is False
    # derived metadata preserved
    assert discarded.duration_s == art.duration_s
    assert discarded.sample_rate == art.sample_rate
    assert discarded.id == art.id


def test_discard_raw_audio_idempotent():
    once = privacy.discard_raw_audio(_artifact())
    twice = privacy.discard_raw_audio(once)
    assert twice.path is None and twice.raw_discarded is True


# --------------------------------------------------------------------------- #
# Privacy: storage / training opt-in + minor protection.
# --------------------------------------------------------------------------- #
def test_should_store_audio_false_by_default():
    policy = privacy.RetentionPolicy()  # store_raw_audio=False default
    consent = privacy.ConsentRecord(learner_id="L1", consented=True,
                                    allow_training=True, timestamp=NOW)
    assert policy.store_raw_audio is False
    assert privacy.should_store_audio(policy, consent) is False


def test_should_store_audio_true_only_on_explicit_optin():
    policy = privacy.RetentionPolicy(store_raw_audio=True, retention_days=30)
    consent = privacy.ConsentRecord(learner_id="L1", consented=True,
                                    allow_training=True, timestamp=NOW)
    assert privacy.should_store_audio(policy, consent) is True


def test_should_store_audio_requires_training_optin():
    policy = privacy.RetentionPolicy(store_raw_audio=True, retention_days=30)
    consent = privacy.ConsentRecord(learner_id="L1", consented=True,
                                    allow_training=False, timestamp=NOW)
    assert privacy.should_store_audio(policy, consent) is False


def test_should_store_audio_requires_positive_retention():
    policy = privacy.RetentionPolicy(store_raw_audio=True, retention_days=0)
    consent = privacy.ConsentRecord(learner_id="L1", consented=True,
                                    allow_training=True, timestamp=NOW)
    assert privacy.should_store_audio(policy, consent) is False


def test_never_store_or_train_on_minors():
    policy = privacy.RetentionPolicy(store_raw_audio=True, retention_days=365)
    minor = privacy.ConsentRecord(learner_id="kid", consented=True,
                                  allow_training=True, is_minor=True, timestamp=NOW)
    assert privacy.should_store_audio(policy, minor) is False
    assert privacy.may_train_on(minor) is False


def test_may_train_on_requires_optin():
    no_optin = privacy.ConsentRecord(learner_id="L1", consented=True,
                                     allow_training=False, timestamp=NOW)
    optin = privacy.ConsentRecord(learner_id="L1", consented=True,
                                  allow_training=True, timestamp=NOW)
    assert privacy.may_train_on(no_optin) is False
    assert privacy.may_train_on(optin) is True


# --------------------------------------------------------------------------- #
# Privacy: events (deterministic, explicit timestamp).
# --------------------------------------------------------------------------- #
def test_make_event_consent_given():
    ev = privacy.make_event(EventType.CONSENT_GIVEN, "L1", NOW, consented=True)
    assert ev.type == EventType.CONSENT_GIVEN
    assert ev.learner_id == "L1"
    assert ev.timestamp == NOW
    assert ev.payload["consented"] is True


def test_consent_event_mirrors_record():
    c = privacy.ConsentRecord(learner_id="L1", consented=True, allow_training=True,
                              is_minor=False, timestamp=NOW)
    ev = privacy.consent_event(c, NOW)
    assert ev.type == EventType.CONSENT_GIVEN
    assert ev.payload == {"consented": True, "allow_training": True, "is_minor": False}


def test_audio_discarded_event():
    ev = privacy.audio_discarded_event(_artifact(), "L1", NOW)
    assert ev.type == EventType.AUDIO_DISCARDED
    assert ev.payload["artifact_id"] == "rec1"
    assert ev.payload["raw_discarded"] is True
