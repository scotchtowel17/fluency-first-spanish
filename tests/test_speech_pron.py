"""Tests for SL-4 pronunciation assessment (intelligibility-calibrated).

Key properties under test:
  * INTELLIGIBILITY NOT NATIVENESS: intelligible/accented productions score high.
  * MULTI-DIALECT false-positive guard (REQUIRED): a Peninsular-variant production
    scored for a LatAm learner (and vice versa) is NOT penalized — the variant is
    accepted (dialect_variant_accepted True) with a high score.
  * FUNCTIONAL-LOAD mapping: /r/-/ɾ/ is 'high'; seseo /s/-/θ/ is 'low'.
  * CONFIDENCE GATE: low ASR/alignment confidence lowers contrast confidence.
  * PHONEME scores stay None whether enable_phoneme is False OR True (Stage-2 gate).
  * ORACLE: is_available False without a key; raises if used without a key.

Determinism: builds synthetic WAV fixtures with known structure; same inputs ->
same outputs (asserted by running score twice).
"""
from __future__ import annotations

import os
import tempfile

import pytest

from app.contracts import Alignment, PronunciationResult, WordAlign
from speech import fixtures, fluency, pronunciation
from speech.pronunciation import OracleAdapter, implicated_contrasts, score, score_phonemes_gop


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _wav_and_features(tmpdir, which="fluent"):
    builder = getattr(fixtures, f"{which}_fixture")
    sig, sr, _truth = builder()
    path = os.path.join(tmpdir, f"{which}.wav")
    fixtures.write_wav(path, sig, sr)
    feats = fluency.extract(path)
    return path, feats


def _alignment(words, conf=0.95):
    return Alignment(
        words=[WordAlign(word=w, start_s=i * 0.4, end_s=i * 0.4 + 0.3, confidence=conf)
               for i, w in enumerate(words)],
        overall_confidence=conf,
    )


# Prosody features with a natural pitch range (synthetic fixtures are monotone, so we
# supply a realistic prosody dict for the intelligibility/nativeness assertions).
def _natural_prosody():
    return {"f0_range_semitones": 6.0, "is_monotone": False, "f0_mean_hz": 150.0}


def _feats(artic_rate=5.0, prosody=None, asr_confidence=0.95):
    return {
        "articulation_rate": artic_rate,
        "prosody": prosody if prosody is not None else _natural_prosody(),
        "asr_confidence": asr_confidence,
    }


# --------------------------------------------------------------------------
# Intelligibility, not nativeness
# --------------------------------------------------------------------------
def test_intelligible_accented_production_scores_high():
    words = ["hola", "quiero", "comer", "ahora"]
    res = score(
        wav_path="ignored.wav",
        transcript=" ".join(words),
        alignment=_alignment(words, conf=0.95),
        fluency_features=_feats(artic_rate=5.0),
        dialect="latam_general",
    )
    assert isinstance(res, PronunciationResult)
    assert res.utterance_score >= 0.85
    assert res.prosody_score >= 0.85
    # Every aligned word is intelligible -> high per-word scores.
    assert all(s >= 0.9 for s in res.word_scores)


def test_monotone_lowers_but_does_not_zero_prosody():
    flat = {"f0_range_semitones": 0.5, "is_monotone": True}
    natural = _natural_prosody()
    assert pronunciation.prosody_score(flat) < pronunciation.prosody_score(natural)
    assert pronunciation.prosody_score(flat) > 0.0  # monotone is a minor issue


def test_rate_plausibility_band():
    # Comfortable band -> 1.0; implausibly slow/fast -> reduced.
    assert pronunciation._rate_plausibility(5.0) == 1.0
    assert pronunciation._rate_plausibility(0.8) < 0.5
    assert pronunciation._rate_plausibility(9.0) < 0.6


def test_deterministic():
    words = ["el", "perro", "corre"]
    args = dict(
        wav_path="x.wav",
        transcript=" ".join(words),
        alignment=_alignment(words),
        fluency_features=_feats(),
        dialect="latam_general",
    )
    a = score(**args)
    b = score(**args)
    assert a.model_dump() == b.model_dump()


# --------------------------------------------------------------------------
# Multi-dialect false-positive guard (REQUIRED)
# --------------------------------------------------------------------------
def _seseo_outcomes(res):
    return [o for o in res.contrast_outcomes if o.kc_id == "phon.seseo_distincion"]


def test_peninsular_variant_not_penalized_for_latam_learner():
    # Transcript with distinción-bearing words (z, ce/ci). A LatAm learner producing
    # (or being scored against) the Peninsular variant must NOT be flagged.
    transcript = "la zapatería en el centro de la ciudad"
    res = score(
        wav_path="x.wav",
        transcript=transcript,
        alignment=_alignment(transcript.split()),
        fluency_features=_feats(),
        dialect="latam_general",
    )
    outs = _seseo_outcomes(res)
    assert outs, "seseo/distinción contrast should be implicated by z/ce/ci"
    for o in outs:
        assert o.dialect_variant_accepted is True
        assert o.score >= 0.9  # high — not penalized
        assert o.functional_load == "low"  # meaning-unchanging


def test_latam_variant_not_penalized_for_peninsular_learner():
    transcript = "la zapatería en el centro de la ciudad"
    res = score(
        wav_path="x.wav",
        transcript=transcript,
        alignment=_alignment(transcript.split()),
        fluency_features=_feats(),
        dialect="peninsular",
    )
    outs = _seseo_outcomes(res)
    assert outs
    for o in outs:
        assert o.dialect_variant_accepted is True
        assert o.score >= 0.9


def test_yeismo_and_s_aspiration_accepted_cross_dialect():
    transcript = "ella llama a los amigos"  # 'll', coda-s in 'los'
    for dialect in ("latam_general", "peninsular", "caribbean", "rioplatense"):
        res = score(
            wav_path="x.wav",
            transcript=transcript,
            alignment=_alignment(transcript.split()),
            fluency_features=_feats(),
            dialect=dialect,
        )
        dialectal = [o for o in res.contrast_outcomes
                     if o.kc_id in ("phon.yeismo", "phon.s_aspiration")]
        assert dialectal, f"expected dialectal contrasts for {dialect}"
        for o in dialectal:
            assert o.dialect_variant_accepted is True
            assert o.score >= 0.9
            assert o.functional_load == "low"


def test_near_zero_false_positives_on_plain_sentence():
    # A plain, intelligible sentence should produce NO penalized contrasts (any
    # dialectal contrast that fires must be accepted, not flagged).
    transcript = "la casa es bonita y grande"
    res = score(
        wav_path="x.wav",
        transcript=transcript,
        alignment=_alignment(transcript.split()),
        fluency_features=_feats(),
        dialect="latam_general",
    )
    penalized = [o for o in res.contrast_outcomes
                 if not o.dialect_variant_accepted and o.score < 0.5]
    assert penalized == []


# --------------------------------------------------------------------------
# Functional-load mapping
# --------------------------------------------------------------------------
def test_tap_trill_is_high_functional_load():
    transcript = "pero el perro corre"
    res = score(
        wav_path="x.wav",
        transcript=transcript,
        alignment=_alignment(transcript.split()),
        fluency_features=_feats(),
        dialect="latam_general",
    )
    tt = [o for o in res.contrast_outcomes if o.kc_id == "phon.r_tap_trill"]
    assert tt, "perro/pero must implicate phon.r_tap_trill"
    assert tt[0].functional_load == "high"
    # tap/trill is a production target, not a dialect variant.
    assert tt[0].dialect_variant_accepted is False


def test_seseo_is_low_functional_load():
    assert pronunciation._FUNCTIONAL_LOAD["phon.seseo_distincion"] == "low"
    assert pronunciation._FUNCTIONAL_LOAD["phon.r_tap_trill"] == "high"
    assert pronunciation._FUNCTIONAL_LOAD["phon.p_b"] == "high"


def test_implicated_contrasts_mapping():
    assert "phon.r_tap_trill" in implicated_contrasts("perro")
    assert "phon.r_tap_trill" in implicated_contrasts("el perro")
    assert "phon.p_b" in implicated_contrasts("peso beso")
    assert "phon.b_v_merger" in implicated_contrasts("baca vaca")
    assert "phon.seseo_distincion" in implicated_contrasts("ciudad")
    assert "phon.yeismo" in implicated_contrasts("llave")
    # order-stable + idempotent
    assert implicated_contrasts("perro perro") == implicated_contrasts("perro")


# --------------------------------------------------------------------------
# Confidence gate
# --------------------------------------------------------------------------
def test_low_confidence_lowers_contrast_confidence():
    transcript = "el perro corre"
    high = score(
        wav_path="x.wav",
        transcript=transcript,
        alignment=_alignment(transcript.split(), conf=0.95),
        fluency_features=_feats(asr_confidence=0.95),
        dialect="latam_general",
    )
    low = score(
        wav_path="x.wav",
        transcript=transcript,
        alignment=_alignment(transcript.split(), conf=0.30),
        fluency_features=_feats(asr_confidence=0.30),
        dialect="latam_general",
    )
    hc = {o.kc_id: o.confidence for o in high.contrast_outcomes}
    lc = {o.kc_id: o.confidence for o in low.contrast_outcomes}
    assert hc and lc
    for kc in hc:
        assert lc[kc] < hc[kc], f"{kc} confidence should drop under low signal"
        assert lc[kc] <= 0.55


# --------------------------------------------------------------------------
# Phoneme scores stay OFF (Stage-2 gate)
# --------------------------------------------------------------------------
def test_phoneme_scores_none_when_flag_off():
    res = score(
        wav_path="x.wav",
        transcript="hola",
        alignment=_alignment(["hola"]),
        fluency_features=_feats(),
        enable_phoneme=False,
    )
    assert res.phoneme_scores is None


def test_phoneme_scores_none_even_when_flag_on():
    res = score(
        wav_path="x.wav",
        transcript="hola",
        alignment=_alignment(["hola"]),
        fluency_features=_feats(),
        enable_phoneme=True,
    )
    assert res.phoneme_scores is None  # Stage-2 benchmark gate not passed


def test_score_phonemes_gop_returns_none():
    assert score_phonemes_gop("x.wav", "hola", None, "latam_general") is None


# --------------------------------------------------------------------------
# Commercial oracle (key-gated)
# --------------------------------------------------------------------------
def test_oracle_unavailable_without_key():
    adapter = OracleAdapter(env={})  # explicit empty env -> no key
    assert adapter.is_available is False


def test_oracle_raises_without_key():
    adapter = OracleAdapter(env={})
    with pytest.raises(RuntimeError):
        adapter.score("x.wav", "hola")


def test_oracle_available_with_key():
    adapter = OracleAdapter(env={"AZURE_SPEECH_KEY": "fake"})
    assert adapter.is_available is True
    assert adapter.provider == "azure"
    spa = OracleAdapter(env={"SPEECHACE_KEY": "fake"})
    assert spa.is_available is True
    assert spa.provider == "speechace"


def test_oracle_not_used_in_scoring_path():
    res = score(
        wav_path="x.wav",
        transcript="hola",
        alignment=_alignment(["hola"]),
        fluency_features=_feats(),
    )
    assert res.oracle_used is False


# --------------------------------------------------------------------------
# End-to-end with real extracted features (fixtures)
# --------------------------------------------------------------------------
def test_end_to_end_with_extracted_features():
    with tempfile.TemporaryDirectory() as d:
        path, feats = _wav_and_features(d, "fluent")
        # Supply a natural prosody overlay (synthetic fixture is monotone by design).
        feats = dict(feats)
        feats["prosody"] = _natural_prosody()
        words = ["hola", "quiero", "comer"]
        res = score(
            wav_path=path,
            transcript=" ".join(words),
            alignment=_alignment(words),
            fluency_features=feats,
            dialect="latam_general",
        )
        assert 0.0 <= res.utterance_score <= 1.0
        assert res.utterance_score >= 0.8  # fluent + intelligible
        assert res.phoneme_scores is None
