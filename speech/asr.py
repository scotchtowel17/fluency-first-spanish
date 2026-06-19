"""ASR + forced-alignment service (SL-2, GPL-isolated process).

Produces a transcript, word-level alignment, and a confidence/reliability flag
for the speech pipeline. Two providers share one interface:

* ``ScriptedProvider`` (DEFAULT, active path) — for scripted tasks (read-aloud /
  shadowing) the reference text is KNOWN, so we do not need lexical ASR at all:
  the transcript IS the target text and we derive word timestamps by distributing
  the reference words across the syllable-nuclei timeline from
  ``speech.fluency.extract`` (de Jong nuclei). When no reference is supplied there
  is no real model to recognise words, so we DEGRADE to a low-confidence empty
  result (``reliable=False``, ``transcript=''``) rather than inventing words — the
  gate must degrade, not hallucinate (anti-hallucination, spec).

* ``FasterWhisperProvider`` (optional, gated) — a lazy MIT-licensed adapter around
  faster-whisper, model size from ``SPEECH_ASR_MODEL`` (default ``tiny``). It is
  only used when explicitly preferred AND available; its average-logprob is mapped
  to a confidence in [0,1]. It is NEVER used as a hard gate on the learner.

Reliability is also gated on out-of-distribution audio: clipping, too-short, and
near-silent recordings are flagged ``reliable=False`` so downstream feedback
degrades to encouragement + a re-record prompt.

This module may import ``speech.fluency`` (GPL, process-isolated). It is NOT
imported by the shippable app (``app/``); the app talks to the speech layer only
across the ``python -m speech.cli`` process boundary.
"""
from __future__ import annotations

import os
import wave
from typing import Dict, List, Optional, Sequence

import numpy as np

from speech import fluency

# --- Reliability / OOD thresholds (conservative; tune in Stage 2) -------------
MIN_DURATION_S = 0.30        # below this there is too little signal to analyse
CLIP_SAMPLE_LEVEL = 0.99     # |sample| at/above this counts as a clipped sample
CLIP_FRACTION_MAX = 0.01     # >1% clipped samples => distorted, unreliable
SILENCE_RMS_MIN = 1e-3       # RMS below this is effectively silence
SILENCE_PEAK_MIN = 1e-2      # peak below this is effectively silence

# Confidence levels.
SCRIPTED_CONFIDENCE = 0.95   # reference text is known => high confidence
DEGRADED_CONFIDENCE = 0.1    # no reference, no model => degraded


# ---------------------------------------------------------------------------
# WAV loading (stdlib only; the shippable contracts carry no audio dep, and we
# keep this provider independent of parselmouth so the no-reference / OOD paths
# do not require the GPL extractor).
# ---------------------------------------------------------------------------
def _read_wav(wav_path: str) -> "tuple[np.ndarray, int, float]":
    """Return (mono float32 samples in [-1,1], sample_rate, duration_s)."""
    with wave.open(wav_path, "rb") as w:
        n_channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        sr = w.getframerate()
        n_frames = w.getnframes()
        raw = w.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 1:
        # 8-bit PCM is unsigned, centred at 128.
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    duration_s = (len(data) / sr) if sr else 0.0
    return data, sr, duration_s


def _reliability_flags(samples: np.ndarray, duration_s: float) -> "tuple[bool, List[str]]":
    """Detect OOD audio (clipping / too-short / near-silence)."""
    notes: List[str] = []
    reliable = True

    if duration_s < MIN_DURATION_S:
        notes.append("too_short")
        reliable = False

    if samples.size == 0:
        notes.append("near_silence")
        return False, notes

    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples))))
    clip_frac = float(np.mean(np.abs(samples) >= CLIP_SAMPLE_LEVEL))

    if clip_frac > CLIP_FRACTION_MAX:
        notes.append("clipping")
        reliable = False
    if rms < SILENCE_RMS_MIN or peak < SILENCE_PEAK_MIN:
        notes.append("near_silence")
        reliable = False

    return reliable, notes


# ---------------------------------------------------------------------------
# Word-timestamp distribution over the nuclei timeline.
# ---------------------------------------------------------------------------
def _tokenize(text: str) -> List[str]:
    return [t for t in text.split() if t]


def _syllables_in_word(word: str) -> int:
    """Cheap Spanish syllable estimate = number of vowel groups (>=1).

    Used only to weight how many syllable-nuclei belong to each word when
    distributing nuclei across the reference tokens; absolute accuracy is not
    required, monotonic grouping is.
    """
    vowels = "aeiouáéíóúüy"
    count = 0
    prev_vowel = False
    for ch in word.lower():
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    return max(1, count)


def _even_spacing(words: Sequence[str], t0: float, t1: float) -> List[Dict]:
    """Fallback: evenly space the words across [t0, t1]."""
    n = len(words)
    span = max(1e-6, t1 - t0)
    step = span / n
    out: List[Dict] = []
    for i, w in enumerate(words):
        start = t0 + i * step
        end = t0 + (i + 1) * step
        out.append({"word": w, "start": round(start, 4), "end": round(end, 4),
                    "confidence": SCRIPTED_CONFIDENCE})
    return out


def distribute_words(
    words: Sequence[str],
    nuclei_times: Sequence[float],
    duration_s: float,
) -> List[Dict]:
    """Map reference ``words`` onto the syllable-nuclei timeline.

    Groups consecutive nuclei into words proportionally to each word's syllable
    estimate, then derives a non-overlapping [start,end] per word from the nuclei
    it owns. Falls back to even spacing across [first nucleus, last nucleus] (or
    [0, duration]) when there are too few nuclei to align.

    Always returns exactly ``len(words)`` monotonic, non-overlapping entries
    bounded by ``duration_s``.
    """
    words = list(words)
    if not words:
        return []

    dur = max(1e-6, float(duration_s))
    nuclei = sorted(float(t) for t in nuclei_times if 0.0 <= float(t) <= dur)

    # Not enough nuclei to anchor word boundaries -> even spacing.
    if len(nuclei) < len(words):
        t0 = nuclei[0] if nuclei else 0.0
        t1 = nuclei[-1] if len(nuclei) >= 2 else dur
        if t1 <= t0:
            t0, t1 = 0.0, dur
        return _even_spacing(words, t0, t1)

    # Allocate nuclei to words proportionally to syllable weight (largest-remainder
    # so the counts sum exactly to len(nuclei) and every word gets >= 1 nucleus).
    weights = [_syllables_in_word(w) for w in words]
    total_w = sum(weights)
    n_nuclei = len(nuclei)
    raw = [w / total_w * n_nuclei for w in weights]
    counts = [max(1, int(np.floor(r))) for r in raw]

    # Reconcile so sum(counts) == n_nuclei while keeping each >= 1.
    diff = n_nuclei - sum(counts)
    if diff > 0:
        # hand extra nuclei to the words with the largest fractional remainder
        order = sorted(range(len(words)), key=lambda i: raw[i] - np.floor(raw[i]),
                       reverse=True)
        for k in range(diff):
            counts[order[k % len(order)]] += 1
    elif diff < 0:
        # remove from words that can spare a nucleus (count > 1), largest first
        order = sorted(range(len(words)), key=lambda i: counts[i], reverse=True)
        k = 0
        while diff < 0:
            i = order[k % len(order)]
            if counts[i] > 1:
                counts[i] -= 1
                diff += 1
            k += 1
            if k > 4 * len(words) and all(c <= 1 for c in counts):
                break

    out: List[Dict] = []
    pos = 0
    prev_end = 0.0
    for wi, w in enumerate(words):
        c = counts[wi]
        owned = nuclei[pos:pos + c]
        pos += c
        first = owned[0]
        last = owned[-1]
        # Start halfway between the previous word's last nucleus and this word's
        # first; end halfway to the next word's first nucleus (or duration).
        start = prev_end if wi > 0 else max(0.0, first - 0.02)
        if pos < len(nuclei):
            nxt = nuclei[pos]
            end = (last + nxt) / 2.0
        else:
            end = min(dur, last + 0.02) if last + 0.02 <= dur else dur
        if end <= start:
            end = min(dur, start + 1e-3)
        out.append({"word": w, "start": round(start, 4), "end": round(end, 4),
                    "confidence": SCRIPTED_CONFIDENCE})
        prev_end = end

    # Clamp the final entry inside the duration.
    if out and out[-1]["end"] > dur:
        out[-1]["end"] = round(dur, 4)
        if out[-1]["end"] <= out[-1]["start"]:
            out[-1]["start"] = round(max(0.0, dur - 1e-3), 4)
    return out


def _overall_confidence(words: Sequence[Dict], fallback: float) -> float:
    if not words:
        return fallback
    return float(np.mean([w.get("confidence", fallback) for w in words]))


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------
class ASRProvider:
    """Provider interface."""

    name = "base"
    is_available = True

    def transcribe(self, wav_path: str, target_text: Optional[str] = None) -> Dict:
        raise NotImplementedError


class ScriptedProvider(ASRProvider):
    """Default provider for scripted (read-aloud / shadowing) tasks.

    With a known reference the transcript is the reference and word timings come
    from the nuclei timeline. With no reference we degrade rather than invent.
    """

    name = "scripted"
    is_available = True

    def transcribe(self, wav_path: str, target_text: Optional[str] = None) -> Dict:
        samples, _sr, duration_s = _read_wav(wav_path)
        reliable, notes = _reliability_flags(samples, duration_s)

        # No reference text: there is no real lexical ASR here, so degrade.
        if target_text is None or not target_text.strip():
            note_list = list(notes)
            note_list.append("no_target_text_degraded")
            return {
                "transcript": "",
                "words": [],
                "confidence": DEGRADED_CONFIDENCE,
                "reliable": False,
                "notes": note_list,
            }

        words = _tokenize(target_text)

        # OOD audio: keep the (known) transcript but flag unreliable and do not
        # assert precise per-word timings — even-space them as a best effort.
        if not reliable:
            spaced = _even_spacing(words, 0.0, max(MIN_DURATION_S, duration_s))
            return {
                "transcript": target_text.strip(),
                "words": spaced,
                "confidence": DEGRADED_CONFIDENCE,
                "reliable": False,
                "notes": list(notes),
            }

        # Reliable scripted path: align reference words to the nuclei timeline.
        feats = fluency.extract(wav_path)
        nuclei = feats.get("nuclei_times", []) or []
        aligned = distribute_words(words, nuclei, duration_s)
        confidence = _overall_confidence(aligned, SCRIPTED_CONFIDENCE)
        out_notes = list(notes)
        out_notes.append("scripted")
        if len(nuclei) < len(words):
            out_notes.append("even_spacing_fallback")
        return {
            "transcript": target_text.strip(),
            "words": aligned,
            "confidence": round(confidence, 4),
            "reliable": True,
            "notes": out_notes,
        }


class FasterWhisperProvider(ASRProvider):
    """Optional MIT-licensed faster-whisper adapter (gated, NEVER a hard gate).

    Lazily imports ``faster_whisper`` and loads the model named by
    ``SPEECH_ASR_MODEL`` (default ``tiny``). ``is_available`` is False when the
    package or model is missing; using it while unavailable raises a clear error.
    """

    name = "faster_whisper"

    def __init__(self, model_size: Optional[str] = None) -> None:
        self.model_size = model_size or os.environ.get("SPEECH_ASR_MODEL", "tiny")
        self._model = None
        self._load_error: Optional[str] = None
        self._available = self._try_load()

    @property
    def is_available(self) -> bool:  # type: ignore[override]
        return self._available

    def _try_load(self) -> bool:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception as exc:  # pragma: no cover - exercised only when installed
            self._load_error = f"faster_whisper not installed: {exc}"
            return False
        try:
            self._model = WhisperModel(self.model_size)
        except Exception as exc:  # pragma: no cover
            self._load_error = f"could not load model '{self.model_size}': {exc}"
            return False
        return True

    @staticmethod
    def _logprob_to_confidence(avg_logprob: float) -> float:
        """Map a Whisper average token log-probability to [0,1] via exp()."""
        return float(min(1.0, max(0.0, float(np.exp(avg_logprob)))))

    def transcribe(self, wav_path: str, target_text: Optional[str] = None) -> Dict:
        if not self._available:
            raise RuntimeError(
                "FasterWhisperProvider is unavailable: "
                f"{self._load_error or 'unknown error'}. "
                "Install faster-whisper or use the ScriptedProvider."
            )

        samples, _sr, duration_s = _read_wav(wav_path)
        reliable, notes = _reliability_flags(samples, duration_s)

        segments, _info = self._model.transcribe(  # type: ignore[union-attr]
            wav_path, language="es", word_timestamps=True,
        )
        words: List[Dict] = []
        transcript_parts: List[str] = []
        seg_confidences: List[float] = []
        for seg in segments:
            transcript_parts.append(seg.text)
            seg_conf = self._logprob_to_confidence(getattr(seg, "avg_logprob", 0.0))
            seg_confidences.append(seg_conf)
            for w in (getattr(seg, "words", None) or []):
                words.append({
                    "word": w.word.strip(),
                    "start": round(float(w.start), 4),
                    "end": round(float(w.end), 4),
                    "confidence": round(float(getattr(w, "probability", seg_conf)), 4),
                })

        transcript = " ".join(p.strip() for p in transcript_parts).strip()
        confidence = float(np.mean(seg_confidences)) if seg_confidences else 0.0
        # faster-whisper is NEVER a hard gate: a low confidence only flags
        # unreliability for the degrade path, it does not block the learner.
        if confidence < 0.3:
            reliable = False
            notes.append("low_asr_confidence")
        return {
            "transcript": transcript,
            "words": words,
            "confidence": round(confidence, 4),
            "reliable": reliable,
            "notes": notes,
        }


def get_asr(prefer_whisper: bool = False) -> ASRProvider:
    """Return an ASR provider.

    Defaults to the ScriptedProvider (the active path). Returns a
    FasterWhisperProvider only when explicitly preferred AND it loaded; otherwise
    falls back to the ScriptedProvider so the caller always gets a usable, never
    hard-gating provider.
    """
    if prefer_whisper:
        fw = FasterWhisperProvider()
        if fw.is_available:
            return fw
    return ScriptedProvider()
