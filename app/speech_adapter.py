"""Main-app side of the speech layer — the GPL-isolation boundary.

The shippable app talks to the (GPL) speech pipeline ONLY across a process
boundary: this adapter shells out to `python -m speech.cli` and parses the JSON
`SpeechAnalysis` from stdout. It NEVER imports `speech.*` or parselmouth, so no
copyleft code is linked into the app process.

It also bridges the speech result onto the EXISTING utterance-fluency interface
(`app.production.fluency.UtteranceAnnotation` → `extract_fluency`), so the speech
layer feeds the methodology-0.1 metrics the rest of the app already understands.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Optional

from app.contracts import AudioArtifact, FluencyMetrics, SpeechAnalysis
from app.production.fluency import UtteranceAnnotation, extract_fluency

# Interpreter that has the speech deps (parselmouth, etc.). In production this
# points at the separate speech service's environment; here it is the same venv.
_SPEECH_PYTHON = os.environ.get("SPEECH_PYTHON", sys.executable)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def analyze_recording(
    wav_path: str,
    target_text: Optional[str] = None,
    dialect: str = "latam_general",
    enable_phoneme: bool = False,
    timeout_s: float = 60.0,
) -> SpeechAnalysis:
    """Run the speech pipeline as a subprocess and return a SpeechAnalysis.

    Degrades safely: on any subprocess/parse failure, returns a `reliable=False`
    analysis (the feedback layer then degrades to encouragement + re-record rather
    than asserting anything) — never raises into the request path.
    """
    cmd = [
        _SPEECH_PYTHON, "-m", "speech.cli", wav_path,
        "--dialect", dialect,
    ]
    if target_text:
        cmd += ["--target-text", target_text]
    if enable_phoneme:
        cmd += ["--enable-phoneme"]
    try:
        proc = subprocess.run(
            cmd, cwd=_REPO_ROOT, capture_output=True, text=True, timeout=timeout_s,
        )
        if proc.returncode != 0:
            return _degraded(wav_path, f"speech subprocess exit {proc.returncode}: {proc.stderr[-300:]}")
        data = json.loads(proc.stdout)
        return SpeechAnalysis.model_validate(data)
    except subprocess.TimeoutExpired:
        return _degraded(wav_path, "speech analysis timed out")
    except (json.JSONDecodeError, ValueError) as e:
        return _degraded(wav_path, f"speech output unparseable: {e}")
    except FileNotFoundError as e:
        return _degraded(wav_path, f"speech runtime unavailable: {e}")


def to_fluency_metrics(analysis: SpeechAnalysis) -> FluencyMetrics:
    """Bridge the speech annotation onto the EXISTING extractor (methodology 0.1)."""
    a = analysis.annotation
    ua = UtteranceAnnotation(
        syllable_count=a.syllable_count,
        phonation_time_s=a.phonation_time_s,
        total_time_s=a.total_time_s,
        runs=list(a.runs),
        silent_pauses=a.silent_pauses,
        filled_pauses=a.filled_pauses,
        mid_clause_pauses=a.mid_clause_pauses,
        end_clause_pauses=a.end_clause_pauses,
        repairs=a.repairs,
    )
    return extract_fluency(ua)


def _degraded(wav_path: str, note: str) -> SpeechAnalysis:
    dur = 0.0
    try:
        import wave  # stdlib only

        with wave.open(wav_path, "rb") as w:
            dur = w.getnframes() / float(w.getframerate() or 16000)
    except Exception:
        pass
    return SpeechAnalysis(
        artifact=AudioArtifact(id="degraded", sample_rate=16000, duration_s=dur),
        transcript="", reliable=False, asr_confidence=0.0, notes=[note],
    )
