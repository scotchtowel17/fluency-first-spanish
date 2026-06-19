"""Synthetic WAV fixtures with KNOWN syllable/pause structure for deterministic
testing. The spec notes no open Spanish phoneme benchmark exists, so we generate
structured audio whose ground-truth (syllable count, silent pauses, runs) is known
by construction — letting us verify the de Jong nuclei extractor numerically.

Real L2-Spanish recordings are required to validate ABSOLUTE pronunciation quality
(Stage 2 human-rater benchmark); these fixtures validate the deterministic
measurement plumbing, not pronunciation accuracy.
"""
from __future__ import annotations

import math
import struct
import wave
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

SR = 16000


@dataclass
class FixtureTruth:
    syllable_count: int
    silent_pauses: int  # pauses >= 0.3s between voiced runs
    runs: List[int]  # syllables per voiced run
    f0_hz: float
    total_s: float
    label: str = ""


def _syllable(dur_s: float, f0: float, sr: int = SR) -> np.ndarray:
    """A vowel-like voiced burst: fundamental + 2 harmonics, vowel amplitude envelope."""
    n = int(sr * dur_s)
    t = np.arange(n) / sr
    env = np.sin(np.pi * np.clip(t / dur_s, 0, 1)) ** 1.5  # smooth rise/fall (one nucleus)
    sig = (np.sin(2 * np.pi * f0 * t)
           + 0.5 * np.sin(2 * np.pi * 2 * f0 * t)
           + 0.25 * np.sin(2 * np.pi * 3 * f0 * t))
    return (0.5 * env * sig).astype(np.float32)


def _silence(dur_s: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(sr * dur_s), dtype=np.float32)


def synth_utterance(
    runs: List[int],
    syl_dur: float = 0.20,
    intra_gap: float = 0.06,
    pause_dur: float = 0.45,
    f0: float = 130.0,
    sr: int = SR,
    label: str = "",
    seed: int = 0,
) -> Tuple[np.ndarray, int, FixtureTruth]:
    """Build an utterance of voiced runs separated by silent pauses.

    `runs` is the syllables-per-run, e.g. [3, 2, 4] => three runs (10 syllables)
    separated by two silent pauses. Intra-run syllables are separated by a short
    gap (< 0.3s, NOT counted as a pause). A little low-level noise is added so the
    intensity contour is realistic.
    """
    rng = np.random.RandomState(seed)
    parts: List[np.ndarray] = [_silence(0.25, sr)]
    for ri, n_syl in enumerate(runs):
        for si in range(n_syl):
            parts.append(_syllable(syl_dur, f0, sr))
            if si != n_syl - 1:
                parts.append(_silence(intra_gap, sr))
        if ri != len(runs) - 1:
            parts.append(_silence(pause_dur, sr))
    parts.append(_silence(0.25, sr))
    sig = np.concatenate(parts)
    sig = sig + rng.normal(0, 0.0015, size=sig.shape).astype(np.float32)  # mild noise floor
    sig = np.clip(sig, -1.0, 1.0)
    truth = FixtureTruth(
        syllable_count=sum(runs), silent_pauses=max(0, len(runs) - 1), runs=list(runs),
        f0_hz=f0, total_s=len(sig) / sr, label=label,
    )
    return sig, sr, truth


def write_wav(path: str, samples: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


# Canonical fixtures used across tests / the eval harness.
def fluent_fixture(**kw):
    # fast, long runs, few pauses (high articulation rate, few mid-clause pauses)
    return synth_utterance([5, 5], syl_dur=0.16, intra_gap=0.04, pause_dur=0.40,
                           label="fluent", **kw)


def disfluent_fixture(**kw):
    # slow, many short runs => many silent pauses (low rate, dysfluent)
    return synth_utterance([2, 1, 2, 1, 2], syl_dur=0.26, intra_gap=0.05, pause_dur=0.55,
                           label="disfluent", **kw)


def single_run_fixture(**kw):
    return synth_utterance([6], syl_dur=0.20, intra_gap=0.05, label="single_run", **kw)
