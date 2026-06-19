"""Deterministic fluency + prosody extraction from real audio (GPL-isolated).

Implements the de Jong & Wempe (2009) intensity-peak syllable-nuclei method on top
of Parselmouth/Praat to compute the Segalowitz speed/breakdown measures directly
from the waveform (methodology 0.1): speech rate, articulation rate, silent-pause
counts/locations, and a syllable-nuclei timeline. Also extracts the F0 contour for
the pitch-overlay UI and a monotone flag (suprasegmental, prosody-first 3.3/4.2).

GPL components (Parselmouth/Praat, the de Jong method) live ONLY here and are run
in a separate process (see speech.cli) so they are never linked into the shippable
app. This module is intentionally NOT imported by `app/`.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import parselmouth
from parselmouth.praat import call

# de Jong & Wempe parameters (defaults from the published script).
SILENCE_DB = 25.0   # peaks below (max99 - SILENCE_DB) are silence
MIN_DIP_DB = 2.0    # a real syllable boundary needs a >= 2 dB dip between peaks
MIN_PAUSE_S = 0.30  # a silent pause must last >= 0.3s (mid-clause threshold, 0.1)
PITCH_FLOOR = 75.0
PITCH_CEIL = 400.0


def _intensity_contour(snd: parselmouth.Sound) -> Tuple[np.ndarray, np.ndarray, float]:
    intensity = snd.to_intensity(minimum_pitch=50.0, time_step=0.01)
    vals = intensity.values[0]  # dB
    times = intensity.xs()
    dt = float(intensity.get_time_step())
    return np.asarray(vals), np.asarray(times), dt


def _voiced_at(pitch: parselmouth.Pitch, t: float) -> bool:
    f0 = pitch.get_value_at_time(t)
    return f0 is not None and not math.isnan(f0) and f0 > 0.0


def extract(wav_path: str) -> Dict:
    """Return deterministic fluency + prosody features for one WAV.

    Keys: syllable_count, phonation_time_s, total_time_s, silent_pauses, runs,
    speech_rate, articulation_rate, nuclei_times, pause_intervals, and prosody
    (f0 stats + contour + stress-mark times). mid/end-clause split and filled
    pauses are assigned later by the pipeline (they need the transcript/alignment).
    """
    snd = parselmouth.Sound(wav_path)
    total_dur = snd.get_total_duration()
    vals, times, dt = _intensity_contour(snd)
    if vals.size == 0:
        return _empty(total_dur)

    finite = vals[np.isfinite(vals)]
    max99 = float(np.quantile(finite, 0.99)) if finite.size else 0.0
    threshold = max99 - SILENCE_DB

    # --- silent regions (intensity below threshold) ---
    sounding = vals >= threshold
    pause_intervals = _runs_below(times, sounding, dt, MIN_PAUSE_S)
    # trim leading/trailing silence for the 'dur' measure
    speech_idx = np.where(sounding)[0]
    if speech_idx.size == 0:
        return _empty(total_dur)
    t_start, t_end = times[speech_idx[0]], times[speech_idx[-1]]
    dur = max(1e-6, t_end - t_start)
    internal_pauses = [(s, e) for (s, e) in pause_intervals if s > t_start + 1e-3 and e < t_end - 1e-3]
    pause_time = sum(e - s for s, e in internal_pauses)
    phonation_time = max(1e-6, dur - pause_time)

    # --- syllable nuclei: intensity peaks, dip-gated, voiced ---
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEIL)
    nuclei_times = _pick_nuclei(vals, times, threshold, pitch)
    syllable_count = len(nuclei_times)

    # --- runs: nuclei grouped by internal silent pauses ---
    runs = _group_runs(nuclei_times, internal_pauses)

    prosody = _prosody(pitch, nuclei_times)

    return {
        "syllable_count": syllable_count,
        "phonation_time_s": round(phonation_time, 4),
        "total_time_s": round(dur, 4),
        "silent_pauses": len(internal_pauses),
        "runs": runs,
        "speech_rate": round(syllable_count / dur, 4),
        "articulation_rate": round(syllable_count / phonation_time, 4),
        "nuclei_times": [round(t, 4) for t in nuclei_times],
        "pause_intervals": [[round(s, 4), round(e, 4)] for s, e in internal_pauses],
        "prosody": prosody,
    }


def _pick_nuclei(vals, times, threshold, pitch) -> List[float]:
    # candidate local maxima above threshold
    peaks = []
    for i in range(1, len(vals) - 1):
        v = vals[i]
        if not np.isfinite(v) or v < threshold:
            continue
        if v >= vals[i - 1] and v > vals[i + 1]:
            peaks.append(i)
    # dip-gating: accept a peak only if separated from the last accepted peak by a
    # >= MIN_DIP_DB intensity dip (merges multiple bumps within one syllable)
    accepted: List[int] = []
    for idx in peaks:
        if not accepted:
            accepted.append(idx)
            continue
        lo = min(vals[accepted[-1] + 1: idx + 1]) if idx > accepted[-1] else vals[idx]
        if (vals[idx] - lo) >= MIN_DIP_DB and (vals[accepted[-1]] - lo) >= MIN_DIP_DB:
            accepted.append(idx)
        elif vals[idx] > vals[accepted[-1]]:
            accepted[-1] = idx  # keep the louder of an unseparated pair
    # voicing requirement
    nuclei = [float(times[i]) for i in accepted if _voiced_at(pitch, float(times[i]))]
    return nuclei


def _runs_below(times, sounding, dt, min_s) -> List[Tuple[float, float]]:
    """Contiguous SILENT intervals (sounding==False) lasting >= min_s."""
    out = []
    i = 0
    n = len(sounding)
    while i < n:
        if not sounding[i]:
            j = i
            while j < n and not sounding[j]:
                j += 1
            start = times[i]
            end = times[j - 1] + dt
            if (end - start) >= min_s:
                out.append((float(start), float(end)))
            i = j
        else:
            i += 1
    return out


def _group_runs(nuclei_times: List[float], pauses: List[Tuple[float, float]]) -> List[int]:
    if not nuclei_times:
        return []
    if not pauses:
        return [len(nuclei_times)]
    bounds = sorted(p[0] for p in pauses)
    runs = []
    count = 0
    bi = 0
    for t in nuclei_times:
        while bi < len(bounds) and t > bounds[bi]:
            runs.append(count)
            count = 0
            bi += 1
        count += 1
    runs.append(count)
    return [r for r in runs if r > 0]


def _prosody(pitch: parselmouth.Pitch, nuclei_times: List[float]) -> Dict:
    f0 = np.asarray(pitch.selected_array["frequency"])
    voiced = f0[f0 > 0]
    times = pitch.xs()
    if voiced.size == 0:
        return {"f0_mean_hz": 0.0, "f0_min_hz": 0.0, "f0_max_hz": 0.0,
                "f0_range_semitones": 0.0, "contour_times_s": [], "contour_f0_hz": [],
                "stress_mark_times_s": [round(t, 4) for t in nuclei_times], "is_monotone": True}
    f0_min, f0_max = float(voiced.min()), float(voiced.max())
    rng_st = 12.0 * math.log2(f0_max / f0_min) if f0_min > 0 else 0.0
    # downsample contour for the UI overlay
    step = max(1, len(times) // 80)
    ct, cf = [], []
    for k in range(0, len(times), step):
        if f0[k] > 0:
            ct.append(round(float(times[k]), 4))
            cf.append(round(float(f0[k]), 2))
    return {
        "f0_mean_hz": round(float(voiced.mean()), 2),
        "f0_min_hz": round(f0_min, 2),
        "f0_max_hz": round(f0_max, 2),
        "f0_range_semitones": round(rng_st, 3),
        "contour_times_s": ct,
        "contour_f0_hz": cf,
        "stress_mark_times_s": [round(t, 4) for t in nuclei_times],
        "is_monotone": rng_st < 2.0,
    }


def _empty(total_dur: float) -> Dict:
    return {
        "syllable_count": 0, "phonation_time_s": 0.0, "total_time_s": round(total_dur, 4),
        "silent_pauses": 0, "runs": [], "speech_rate": 0.0, "articulation_rate": 0.0,
        "nuclei_times": [], "pause_intervals": [],
        "prosody": {"f0_mean_hz": 0.0, "f0_min_hz": 0.0, "f0_max_hz": 0.0,
                    "f0_range_semitones": 0.0, "contour_times_s": [], "contour_f0_hz": [],
                    "stress_mark_times_s": [], "is_monotone": True},
    }
