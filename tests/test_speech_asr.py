"""Tests for the ASR + forced-alignment service (SL-2).

Deterministic: synthetic WAV fixtures with known structure, scripted provider as
the active path. No wall-clock / random inside the library; fixtures seeded.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from speech import fixtures
from speech.asr import (
    DEGRADED_CONFIDENCE,
    FasterWhisperProvider,
    ScriptedProvider,
    distribute_words,
    get_asr,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _write_fixture(tmp_path, maker=fixtures.fluent_fixture, name="utt.wav"):
    samples, sr, truth = maker()
    path = os.path.join(str(tmp_path), name)
    fixtures.write_wav(path, samples, sr)
    return path, sr, truth, samples


def _assert_monotonic_nonoverlapping(words, duration_s):
    prev_end = -1e-9
    for w in words:
        assert w["start"] <= w["end"], f"start>end in {w}"
        assert w["start"] >= prev_end - 1e-6, f"overlap at {w} (prev_end={prev_end})"
        assert 0.0 - 1e-6 <= w["start"] <= duration_s + 1e-6
        assert 0.0 - 1e-6 <= w["end"] <= duration_s + 1e-6
        prev_end = w["end"]


# ---------------------------------------------------------------------------
# ScriptedProvider — the active, default path
# ---------------------------------------------------------------------------
def test_scripted_transcript_equals_target(tmp_path):
    path, sr, truth, samples = _write_fixture(tmp_path)
    target = "hola que tal como estas hoy en este momento"
    res = ScriptedProvider().transcribe(path, target_text=target)

    assert res["transcript"] == target
    assert res["reliable"] is True
    assert res["confidence"] > 0.5


def test_scripted_word_count_matches_tokens(tmp_path):
    path, sr, truth, samples = _write_fixture(tmp_path)
    target = "uno dos tres cuatro cinco"
    res = ScriptedProvider().transcribe(path, target_text=target)
    assert len(res["words"]) == len(target.split())
    assert [w["word"] for w in res["words"]] == target.split()


def test_scripted_timestamps_monotonic_within_duration(tmp_path):
    path, sr, truth, samples = _write_fixture(tmp_path)
    duration_s = len(samples) / sr
    target = "hola mundo bonito y grande"
    res = ScriptedProvider().transcribe(path, target_text=target)
    _assert_monotonic_nonoverlapping(res["words"], duration_s)


def test_scripted_many_words_few_nuclei_even_spacing(tmp_path):
    # More words than nuclei forces the even-spacing fallback; still valid output.
    path, sr, truth, samples = _write_fixture(
        tmp_path, maker=fixtures.single_run_fixture
    )
    duration_s = len(samples) / sr
    target = " ".join(f"w{i}" for i in range(40))
    res = ScriptedProvider().transcribe(path, target_text=target)
    assert len(res["words"]) == 40
    _assert_monotonic_nonoverlapping(res["words"], duration_s)
    assert "even_spacing_fallback" in res["notes"]


def test_no_target_text_degrades(tmp_path):
    path, sr, truth, samples = _write_fixture(tmp_path)
    res = ScriptedProvider().transcribe(path, target_text=None)
    assert res["reliable"] is False
    assert res["transcript"] == ""
    assert res["words"] == []
    assert res["confidence"] == DEGRADED_CONFIDENCE
    assert "no_target_text_degraded" in res["notes"]


def test_empty_target_text_degrades(tmp_path):
    path, sr, truth, samples = _write_fixture(tmp_path)
    res = ScriptedProvider().transcribe(path, target_text="   ")
    assert res["reliable"] is False
    assert res["transcript"] == ""


# ---------------------------------------------------------------------------
# Reliability / OOD flags
# ---------------------------------------------------------------------------
def test_too_short_audio_unreliable(tmp_path):
    # 0.1s of tone -> below MIN_DURATION_S.
    sr = fixtures.SR
    n = int(0.1 * sr)
    t = np.arange(n) / sr
    samples = (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    path = os.path.join(str(tmp_path), "short.wav")
    fixtures.write_wav(path, samples, sr)

    res = ScriptedProvider().transcribe(path, target_text="hola que tal")
    assert res["reliable"] is False
    assert "too_short" in res["notes"]


def test_clipped_audio_unreliable(tmp_path):
    sr = fixtures.SR
    n = int(1.0 * sr)
    t = np.arange(n) / sr
    # Drive a tone hard so a large fraction of samples saturate at +-1.
    samples = np.clip(5.0 * np.sin(2 * np.pi * 150 * t), -1.0, 1.0).astype(np.float32)
    path = os.path.join(str(tmp_path), "clip.wav")
    fixtures.write_wav(path, samples, sr)

    res = ScriptedProvider().transcribe(path, target_text="hola que tal")
    assert res["reliable"] is False
    assert "clipping" in res["notes"]


def test_near_silence_unreliable(tmp_path):
    sr = fixtures.SR
    samples = np.zeros(int(1.0 * sr), dtype=np.float32)
    path = os.path.join(str(tmp_path), "silence.wav")
    fixtures.write_wav(path, samples, sr)

    res = ScriptedProvider().transcribe(path, target_text="hola que tal")
    assert res["reliable"] is False
    assert "near_silence" in res["notes"]


def test_clipped_keeps_known_transcript_but_unreliable(tmp_path):
    # OOD audio with a known reference: transcript preserved, flagged unreliable.
    sr = fixtures.SR
    n = int(1.0 * sr)
    t = np.arange(n) / sr
    samples = np.clip(5.0 * np.sin(2 * np.pi * 150 * t), -1.0, 1.0).astype(np.float32)
    path = os.path.join(str(tmp_path), "clip2.wav")
    fixtures.write_wav(path, samples, sr)

    target = "uno dos tres"
    res = ScriptedProvider().transcribe(path, target_text=target)
    assert res["transcript"] == target
    assert res["reliable"] is False
    assert res["confidence"] == DEGRADED_CONFIDENCE
    _assert_monotonic_nonoverlapping(res["words"], max(0.3, len(samples) / sr))


# ---------------------------------------------------------------------------
# distribute_words unit behaviour
# ---------------------------------------------------------------------------
def test_distribute_words_count_and_bounds():
    nuclei = [0.5, 0.7, 1.0, 1.3, 1.6, 1.9]
    words = ["hola", "que", "tal"]
    out = distribute_words(words, nuclei, duration_s=2.5)
    assert [w["word"] for w in out] == words
    _assert_monotonic_nonoverlapping(out, 2.5)


def test_distribute_words_no_nuclei_even_spacing():
    out = distribute_words(["a", "b", "c", "d"], [], duration_s=4.0)
    assert len(out) == 4
    _assert_monotonic_nonoverlapping(out, 4.0)


def test_distribute_words_empty():
    assert distribute_words([], [0.1, 0.2], duration_s=1.0) == []


# ---------------------------------------------------------------------------
# get_asr selection + FasterWhisper gating
# ---------------------------------------------------------------------------
def test_get_asr_default_is_scripted():
    assert isinstance(get_asr(), ScriptedProvider)


def test_get_asr_prefer_whisper_falls_back_when_unavailable():
    # In this environment faster_whisper is not installed; must fall back.
    provider = get_asr(prefer_whisper=True)
    assert isinstance(provider, ScriptedProvider)


def test_faster_whisper_unavailable_raises_when_used():
    fw = FasterWhisperProvider()
    if fw.is_available:
        pytest.skip("faster_whisper installed in this environment")
    with pytest.raises(RuntimeError):
        fw.transcribe("/nonexistent.wav", target_text="hola")
