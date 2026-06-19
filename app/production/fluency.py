"""Utterance-fluency metric extraction (Segalowitz 2010; methodology 0.1).

Speaking progress is measured by *utterance fluency* — observable temporal
properties of speech — not by latency-to-respond. The primary KPI is the
articulation rate and the distribution/placement of pauses (mid-clause pauses
are the worst kind, 0.1); filled pauses (native-like fillers) are tracked
separately from silent pauses because they raise *perceived* fluency (4.9).

The input is a lightweight transcript annotation (counts a human or ASR pass
can produce). All ratios guard against divide-by-zero deterministically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from app.contracts import FluencyMetrics


@dataclass
class UtteranceAnnotation:
    """Counts extracted from one spoken sample (Segalowitz temporal measures).

    - ``syllable_count``: total syllables produced.
    - ``phonation_time_s``: seconds actually spent phonating (speech, not pauses).
    - ``total_time_s``: wall-clock duration of the sample (phonation + pauses).
    - ``runs``: syllables per run between pauses (a "run" is an uninterrupted
      stretch of speech); ``mean(runs)`` is the mean length of run.
    - ``silent_pauses`` / ``filled_pauses``: counts of each pause kind. Filled
      pauses ("eh", "este") are distinguished from silent gaps (4.9).
    - ``mid_clause_pauses`` / ``end_clause_pauses``: WHERE pauses fall. Mid-clause
      pauses signal dysfluent on-line planning (0.1).
    - ``repairs``: false starts + self-corrections.
    """

    syllable_count: int = 0
    phonation_time_s: float = 0.0
    total_time_s: float = 0.0
    runs: List[int] = field(default_factory=list)
    silent_pauses: int = 0
    filled_pauses: int = 0
    mid_clause_pauses: int = 0
    end_clause_pauses: int = 0
    repairs: int = 0


def _safe_div(numerator: float, denominator: float) -> float:
    """Deterministic divide-by-zero guard: 0.0 when the denominator is 0."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def extract_fluency(ann: UtteranceAnnotation) -> FluencyMetrics:
    """Compute Segalowitz utterance-fluency metrics from one annotation.

    - articulation_rate = syllables / phonation_time (syll/sec of phonation)
    - mean_length_of_run = mean(runs)
    - *_pause_ratio = that pause kind / total pauses (silent + filled)
    - mid_clause_pause_ratio = mid-clause pauses / total pauses
    - repair_rate = repairs / syllables * 100 (per 100 syllables)
    """
    total_pauses = ann.silent_pauses + ann.filled_pauses

    articulation_rate = _safe_div(ann.syllable_count, ann.phonation_time_s)
    mean_length_of_run = _safe_div(sum(ann.runs), len(ann.runs)) if ann.runs else 0.0
    mid_clause_pause_ratio = _safe_div(ann.mid_clause_pauses, total_pauses)
    silent_pause_ratio = _safe_div(ann.silent_pauses, total_pauses)
    filled_pause_ratio = _safe_div(ann.filled_pauses, total_pauses)
    repair_rate = _safe_div(ann.repairs, ann.syllable_count) * 100.0

    # Ratios are clamped to the contract's [0,1] bound defensively (mid-clause
    # pauses are a strict subset of total pauses, so this is normally a no-op).
    def _clamp01(x: float) -> float:
        return max(0.0, min(1.0, x))

    return FluencyMetrics(
        articulation_rate=articulation_rate,
        mean_length_of_run=mean_length_of_run,
        mid_clause_pause_ratio=_clamp01(mid_clause_pause_ratio),
        silent_pause_ratio=_clamp01(silent_pause_ratio),
        filled_pause_ratio=_clamp01(filled_pause_ratio),
        repair_rate=repair_rate,
        n_samples=1,
    )


def update_running_fluency(metrics: FluencyMetrics, new: FluencyMetrics) -> FluencyMetrics:
    """Fold a new sample's metrics into a running mean (incremental, by n_samples).

    Returns a fresh FluencyMetrics with n_samples = metrics.n_samples + new.n_samples.
    If the running aggregate is empty (n_samples == 0) the new sample is adopted
    as-is. Deterministic; no clock/random reads.
    """
    n_old = metrics.n_samples
    n_new = new.n_samples if new.n_samples > 0 else 1
    if n_old == 0:
        return FluencyMetrics(
            articulation_rate=new.articulation_rate,
            mean_length_of_run=new.mean_length_of_run,
            mid_clause_pause_ratio=new.mid_clause_pause_ratio,
            silent_pause_ratio=new.silent_pause_ratio,
            filled_pause_ratio=new.filled_pause_ratio,
            repair_rate=new.repair_rate,
            n_samples=n_new,
        )
    total = n_old + n_new

    def _mean(old_v: float, new_v: float) -> float:
        return (old_v * n_old + new_v * n_new) / total

    return FluencyMetrics(
        articulation_rate=_mean(metrics.articulation_rate, new.articulation_rate),
        mean_length_of_run=_mean(metrics.mean_length_of_run, new.mean_length_of_run),
        mid_clause_pause_ratio=_mean(metrics.mid_clause_pause_ratio, new.mid_clause_pause_ratio),
        silent_pause_ratio=_mean(metrics.silent_pause_ratio, new.silent_pause_ratio),
        filled_pause_ratio=_mean(metrics.filled_pause_ratio, new.filled_pause_ratio),
        repair_rate=_mean(metrics.repair_rate, new.repair_rate),
        n_samples=total,
    )
