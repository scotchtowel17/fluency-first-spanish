"""Speech pipeline orchestration (GPL-isolated process).

Assembles the deterministic measurement result from one WAV:
  fluency (de Jong/Parselmouth) + ASR/alignment (scripted/optional whisper)
  + clause-located pauses + intelligibility-calibrated pronunciation
-> a single SpeechAnalysis. The deterministic measurement is the source of truth;
the LLM (in the app, behind the gate) only words the feedback.

Imports app.contracts (pure pydantic, no GPL) for the schema and the GPL speech
modules for the measurement. Invoked across a process boundary by speech.cli.
"""
from __future__ import annotations

import hashlib
import wave
from typing import Optional

from app.contracts import (
    Alignment,
    AnnotationDTO,
    AudioArtifact,
    ProsodySummary,
    SpeechAnalysis,
    WordAlign,
)
from speech import asr as asr_mod
from speech import clauses, fluency, pronunciation


def _wav_meta(wav_path: str) -> tuple:
    try:
        with wave.open(wav_path, "rb") as w:
            sr = w.getframerate() or 16000
            ch = w.getnchannels() or 1
            n = w.getnframes()
            dur = n / float(sr)
            return sr, ch, n, dur
    except Exception:
        return 16000, 1, 0, 0.0


def analyze(
    wav_path: str,
    target_text: Optional[str] = None,
    dialect: str = "latam_general",
    enable_phoneme: bool = False,
) -> SpeechAnalysis:
    sr, ch, n_samples, dur = _wav_meta(wav_path)
    artifact = AudioArtifact(
        id="rec_" + hashlib.sha1(wav_path.encode()).hexdigest()[:10],
        sample_rate=sr, channels=ch, n_samples=n_samples, duration_s=round(dur, 4),
        path=wav_path,
    )

    feat = fluency.extract(wav_path)  # deterministic GPL measurement

    asr_res = asr_mod.get_asr().transcribe(wav_path, target_text)
    words = [
        WordAlign(word=w["word"], start_s=float(w["start"]), end_s=float(w["end"]),
                  confidence=float(w.get("confidence", 1.0)))
        for w in asr_res.get("words", [])
    ]
    alignment = Alignment(words=words, overall_confidence=float(asr_res.get("confidence", 1.0)))
    transcript = asr_res.get("transcript", "")

    # pause LOCATION (mid vs end clause) + filled pauses + repairs from transcript
    pause_intervals = [tuple(p) for p in feat.get("pause_intervals", [])]
    loc = clauses.label_pauses(pause_intervals, asr_res.get("words", []))
    annotation = AnnotationDTO(
        syllable_count=feat["syllable_count"],
        phonation_time_s=feat["phonation_time_s"],
        total_time_s=feat["total_time_s"],
        runs=list(feat["runs"]),
        silent_pauses=feat["silent_pauses"],
        filled_pauses=clauses.count_filled_pauses(transcript),
        mid_clause_pauses=loc["mid_clause_pauses"],
        end_clause_pauses=loc["end_clause_pauses"],
        repairs=clauses.count_repairs(transcript),
    )

    prosody = ProsodySummary(**feat["prosody"])

    feat_for_pron = dict(feat)
    feat_for_pron["target_text"] = target_text
    pron = pronunciation.score(wav_path, transcript, alignment, feat_for_pron, dialect, enable_phoneme)

    notes = list(asr_res.get("notes", []))
    reliable = bool(asr_res.get("reliable", True))

    return SpeechAnalysis(
        artifact=artifact, transcript=transcript, target_text=target_text,
        alignment=alignment, annotation=annotation, prosody=prosody, pronunciation=pron,
        asr_confidence=float(asr_res.get("confidence", 1.0)), reliable=reliable, notes=notes,
    )
