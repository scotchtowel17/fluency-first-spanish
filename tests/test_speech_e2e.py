"""SL-5 end-to-end: the speech layer through the real API + real audio pipeline.

Drives consent -> record (real WAV fixture through the subprocess pipeline) ->
deferred grounded feedback -> re-record loop -> phoneme gate. Exercises the GPL-
isolation boundary (the API spawns `python -m speech.cli`), the privacy default
(raw audio discarded), and the spec guardrails (no hard gate, deferred feedback,
phoneme scores off).
"""
from __future__ import annotations

import base64
import os
import tempfile

import numpy as np
from fastapi.testclient import TestClient

from app.api.main import app
from speech import fixtures as F

client = TestClient(app)


def _b64(gen=None, samples=None, sr=16000):
    if gen is not None:
        samples, sr, _ = gen(seed=5)
    p = os.path.join(tempfile.gettempdir(), "e2e_speech.wav")
    F.write_wav(p, samples, sr)
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _learner():
    return client.post("/api/onboarding", json={"domains": ["travel"]}).json()["learner_id"]


def test_speech_requires_consent():
    lid = _learner()
    r = client.post(f"/api/speech/{lid}/record", json={"wav_base64": _b64(F.fluent_fixture)})
    assert r.status_code == 403  # consent gate (privacy)


def test_speech_record_feedback_and_rerecord():
    lid = _learner()
    assert client.post(f"/api/speech/{lid}/consent", json={"consented": True}).json()["consented"]

    out = client.post(f"/api/speech/{lid}/record", json={
        "wav_base64": _b64(F.fluent_fixture),
        "target_text": "hola me llamo ana y vivo aqui",
        "dialect": "latam_general",
    }).json()
    assert out["reliable"] is True and out["degraded"] is False
    assert out["transcript"] == "hola me llamo ana y vivo aqui"
    assert out["fluency"]["articulation_rate"] > 0  # REAL measured fluency from audio
    assert "is_monotone" in out["prosody"]
    assert out["pronunciation"]["phoneme_available"] is False  # gated off (Stage 2)
    # deferred feedback only (free production never interrupted)
    if out["debrief"]:
        assert out["debrief"]["timing"] == "deferred_debrief"
    assert out["rerecord_token"]

    # re-record (modified-output loop) with a more fluent take
    rr = client.post(f"/api/speech/{lid}/rerecord", json={
        "wav_base64": _b64(F.single_run_fixture),
        "rerecord_token": out["rerecord_token"],
        "target_text": "hola me llamo ana",
    }).json()
    assert rr["closed"] is True
    assert "articulation_rate_after" in rr

    # the speech analysis updated the learner's measured fluency on the dashboard
    dash = client.get(f"/api/dashboard/{lid}").json()
    assert dash["fluency"]["articulation_rate"] > 0


def test_speech_low_confidence_degrades_not_hallucinates():
    lid = _learner()
    client.post(f"/api/speech/{lid}/consent", json={"consented": True})
    # near-silence audio with NO target text -> ASR cannot produce words -> degrade
    silence = np.zeros(16000, dtype=np.float32)
    out = client.post(f"/api/speech/{lid}/record", json={"wav_base64": _b64(samples=silence)}).json()
    assert out["reliable"] is False and out["degraded"] is True
    assert out["debrief"] is None  # never asserts a correction on unreliable audio
    assert "feedback_degraded" in out["events"]


def test_speech_privacy_discards_raw_audio_by_default():
    lid = _learner()
    client.post(f"/api/speech/{lid}/consent", json={"consented": True})
    client.post(f"/api/speech/{lid}/record", json={
        "wav_base64": _b64(F.fluent_fixture), "target_text": "hola me llamo ana"})
    from app.api import session as s
    events = [e.type.value for e in s.STORE.get(lid).log.events]
    assert "audio_discarded" in events  # features-not-audio default


def test_phoneme_scores_gated_off():
    g = client.get("/api/speech/phoneme-gate").json()
    assert g["unlocked"] is False
    assert g["thresholds"]["phoneme_pcc_min"] == 0.6


def test_speech_invalid_audio_400():
    lid = _learner()
    client.post(f"/api/speech/{lid}/consent", json={"consented": True})
    r = client.post(f"/api/speech/{lid}/record", json={"wav_base64": "not-valid-base64!!!"})
    assert r.status_code == 400


# ---- review-fix regression tests ----

def test_minor_cannot_opt_into_training():
    lid = _learner()
    out = client.post(f"/api/speech/{lid}/consent",
                      json={"consented": True, "is_minor": True, "allow_training": True}).json()
    assert out["allow_training"] is False  # minors never opt into retention/training (COPPA/GDPR-K)


def test_raw_audio_discarded_even_with_training_optin():
    # VP-1: the temp WAV must be unlinked + AUDIO_DISCARDED logged even on the opt-in path
    lid = _learner()
    client.post(f"/api/speech/{lid}/consent", json={"consented": True, "allow_training": True})
    client.post(f"/api/speech/{lid}/record", json={
        "wav_base64": _b64(F.fluent_fixture), "target_text": "hola me llamo ana"})
    from app.api import session as s
    assert "audio_discarded" in [e.type.value for e in s.STORE.get(lid).log.events]


def test_speech_emits_measurement_event_for_harness():
    lid = _learner()
    client.post(f"/api/speech/{lid}/consent", json={"consented": True})
    client.post(f"/api/speech/{lid}/record", json={
        "wav_base64": _b64(F.fluent_fixture), "target_text": "hola me llamo ana"})
    from app.api import session as s
    from app.contracts import EventType
    meas = s.STORE.get(lid).log.of_type(EventType.MEASUREMENT)
    assert any(e.payload.get("source") == "speech" for e in meas)


def test_phon_kc_not_advanced_without_phoneme_evidence():
    # SPEECH-KC-ALWAYS-CORRECT: no phon-KC mastery is written from placeholder scores
    lid = _learner()
    client.post(f"/api/speech/{lid}/consent", json={"consented": True})
    out = client.post(f"/api/speech/{lid}/record", json={
        "wav_base64": _b64(F.fluent_fixture), "target_text": "hola me llamo ana"}).json()
    assert out["kc_updates"] == []  # gated off until the Stage-2 phoneme benchmark


def test_rerecord_token_is_single_use():
    lid = _learner()
    client.post(f"/api/speech/{lid}/consent", json={"consented": True})
    out = client.post(f"/api/speech/{lid}/record", json={
        "wav_base64": _b64(F.fluent_fixture), "target_text": "hola me llamo ana"}).json()
    tok = out["rerecord_token"]
    body = {"wav_base64": _b64(F.single_run_fixture), "rerecord_token": tok, "target_text": "hola me llamo ana"}
    assert client.post(f"/api/speech/{lid}/rerecord", json=body).status_code == 200
    # replay with the same token must fail (no re-mutation)
    assert client.post(f"/api/speech/{lid}/rerecord", json=body).status_code == 404
