"""Evaluation harness + benchmark gate for the speech layer (SL-6).

Two jobs:

1. METRICS. Score predicted-vs-human-label arrays with THREE complementary
   metrics — Pearson r (pcc), Spearman rank r, and MSE. We report all three on
   purpose: PCC measures linear association and can overstate quality on ordinal
   rubric scores (it rewards a strong linear trend even when the rank order or the
   absolute calibration is off), so Spearman (rank fidelity) and MSE (absolute
   error) are reported alongside it. This mirrors the pronunciation-assessment
   literature (Speechocean762 et al.), which judges systems on PCC against human
   raters.

2. THE PHONEME GATE. User-facing phoneme-level scores are a known over-claiming
   risk (nativeness, not intelligibility). They stay OFF behind a feature flag
   until a Stage-2 benchmark against REAL Spanish human labels clears
   `BenchmarkGate`. With no Spanish human labels yet, the gate returns False and
   phoneme scores remain withheld (the pipeline should emit PHONEME_GATE_BLOCKED).

Plus a smoke harness (`run_fluency_fixtures`) that runs the synthetic fixtures
through the GPL-isolated `speech.fluency.extract` and checks recovered syllable
counts against known ground truth — proving the measurement pipeline runs end to
end. All metrics are numpy-only (no scipy) and deterministic.
"""
from __future__ import annotations

import math
import os
import tempfile
from typing import Dict, List, Sequence

import numpy as np

from app.contracts import ContrastOutcome


# --------------------------------------------------------------------------- #
# Metrics — report ALL THREE (PCC can overstate ordinal quality).
# --------------------------------------------------------------------------- #
def _as_float_array(x: Sequence[float]) -> np.ndarray:
    return np.asarray(list(x), dtype=np.float64)


def pcc(pred: Sequence[float], label: Sequence[float]) -> float:
    """Pearson product-moment correlation coefficient in [-1, 1].

    Returns 1.0 for identical (non-constant) arrays. If either side is constant
    (zero variance) the correlation is undefined; we return 0.0 (no measurable
    linear association) rather than NaN so downstream gating stays numeric.
    """
    p, l = _as_float_array(pred), _as_float_array(label)
    if p.size != l.size:
        raise ValueError(f"pcc: length mismatch {p.size} vs {l.size}")
    if p.size < 2:
        return 0.0
    p_c = p - p.mean()
    l_c = l - l.mean()
    denom = math.sqrt(float(np.dot(p_c, p_c)) * float(np.dot(l_c, l_c)))
    if denom == 0.0:
        return 0.0
    r = float(np.dot(p_c, l_c) / denom)
    return max(-1.0, min(1.0, r))


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-rank transform (ties share the mean of their rank span)."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=np.float64)
    ranks[order] = np.arange(1, a.size + 1, dtype=np.float64)
    # resolve ties to average rank
    sorted_a = a[order]
    i = 0
    n = a.size
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            avg = (i + 1 + j + 1) / 2.0  # average of 1-based ranks in [i, j]
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def spearman(pred: Sequence[float], label: Sequence[float]) -> float:
    """Spearman rank correlation in [-1, 1] (Pearson on average ranks).

    Reported alongside PCC because it captures ordinal/monotone agreement — the
    quality that matters for a rubric score — without rewarding spurious linear
    scale. Returns 1.0 for any strictly order-preserving prediction.
    """
    p, l = _as_float_array(pred), _as_float_array(label)
    if p.size != l.size:
        raise ValueError(f"spearman: length mismatch {p.size} vs {l.size}")
    if p.size < 2:
        return 0.0
    return pcc(_rankdata(p), _rankdata(l))


def mse(pred: Sequence[float], label: Sequence[float]) -> float:
    """Mean squared error; 0.0 for identical arrays (absolute-calibration check)."""
    p, l = _as_float_array(pred), _as_float_array(label)
    if p.size != l.size:
        raise ValueError(f"mse: length mismatch {p.size} vs {l.size}")
    if p.size == 0:
        return 0.0
    diff = p - l
    return float(np.dot(diff, diff) / p.size)


def all_metrics(pred: Sequence[float], label: Sequence[float]) -> Dict[str, float]:
    """Convenience: all three metrics in one dict."""
    return {"pcc": pcc(pred, label), "spearman": spearman(pred, label),
            "mse": mse(pred, label)}


# --------------------------------------------------------------------------- #
# Multi-dialect fairness — accepted variants must NOT be scored as errors.
# --------------------------------------------------------------------------- #
def dialect_false_positive_rate(outcomes: Sequence[ContrastOutcome]) -> float:
    """Fraction of dialect-accepted contrasts that were WRONGLY flagged as errors.

    A `ContrastOutcome` with `dialect_variant_accepted=True` represents a
    legitimate regional pronunciation (e.g. Rioplatense /ʃ/, Caribbean /s/-aspiration)
    that MUST NOT be penalized (intelligibility, not nativeness; spec 4.2). We treat
    a low score on such an item as a false positive. Over all accepted-variant items,
    this returns the fraction scored below `error_threshold`; near-zero is the goal.
    Returns 0.0 when there are no accepted-variant items (vacuously fair).
    """
    error_threshold = 0.5
    accepted = [o for o in outcomes if o.dialect_variant_accepted]
    if not accepted:
        return 0.0
    wrongly_scored = sum(1 for o in accepted if o.score < error_threshold)
    return wrongly_scored / len(accepted)


# --------------------------------------------------------------------------- #
# The phoneme benchmark gate.
# --------------------------------------------------------------------------- #
class BenchmarkGate:
    """Gate that unlocks user-facing phoneme scores only when a Stage-2 benchmark
    against real Spanish human labels clears every threshold.

    Defaults encode the spec's conservative bar: phoneme PCC >= 0.6, utterance PCC
    >= 0.7, dialect false-positive rate <= 0.02. With no Spanish human labels
    (missing/empty metrics) the gate returns False, BLOCKING phoneme scores and
    signalling the pipeline to emit PHONEME_GATE_BLOCKED.
    """

    def __init__(
        self,
        phoneme_pcc_min: float = 0.6,
        utterance_pcc_min: float = 0.7,
        max_dialect_fp: float = 0.02,
    ) -> None:
        self.phoneme_pcc_min = phoneme_pcc_min
        self.utterance_pcc_min = utterance_pcc_min
        self.max_dialect_fp = max_dialect_fp

    def phoneme_unlocked(self, metrics: Dict[str, float]) -> bool:
        """True iff phoneme PCC, utterance PCC, and dialect FP all clear the bar.

        `metrics` keys: 'phoneme_pcc', 'utterance_pcc', 'dialect_fp'. A missing
        phoneme/utterance PCC (no human-labeled benchmark) means NOT unlocked. A
        missing dialect_fp is treated as the worst case (1.0) so absence of fairness
        evidence cannot unlock the gate.
        """
        if not metrics:
            return False
        phoneme = metrics.get("phoneme_pcc")
        utterance = metrics.get("utterance_pcc")
        if phoneme is None or utterance is None:
            return False
        dialect_fp = metrics.get("dialect_fp", 1.0)
        return (
            phoneme >= self.phoneme_pcc_min
            and utterance >= self.utterance_pcc_min
            and dialect_fp <= self.max_dialect_fp
        )

    def block_reason(self, metrics: Dict[str, float]) -> str:
        """Human-readable reason phoneme scores are withheld (for PHONEME_GATE_BLOCKED)."""
        if not metrics:
            return "no Spanish human-labeled benchmark available; phoneme scores withheld"
        reasons: List[str] = []
        if metrics.get("phoneme_pcc") is None:
            reasons.append("phoneme PCC unmeasured")
        elif metrics["phoneme_pcc"] < self.phoneme_pcc_min:
            reasons.append(
                f"phoneme PCC {metrics['phoneme_pcc']:.3f} < {self.phoneme_pcc_min}"
            )
        if metrics.get("utterance_pcc") is None:
            reasons.append("utterance PCC unmeasured")
        elif metrics["utterance_pcc"] < self.utterance_pcc_min:
            reasons.append(
                f"utterance PCC {metrics['utterance_pcc']:.3f} < {self.utterance_pcc_min}"
            )
        dialect_fp = metrics.get("dialect_fp", 1.0)
        if dialect_fp > self.max_dialect_fp:
            reasons.append(f"dialect FP {dialect_fp:.3f} > {self.max_dialect_fp}")
        return "; ".join(reasons) if reasons else "gate satisfied"


# --------------------------------------------------------------------------- #
# Fixture smoke harness — prove the pipeline runs on the synthetic WAVs.
# --------------------------------------------------------------------------- #
def run_fluency_fixtures() -> List[Dict]:
    """Run the canonical fixtures through speech.fluency.extract and report
    recovered syllable counts vs ground truth.

    Returns one dict per fixture with: label, true_syllable_count,
    extracted_syllable_count, syllable_abs_error, true_silent_pauses,
    extracted_silent_pauses, true_runs, extracted_runs. This is a smoke test that
    the GPL-isolated extractor actually runs on real waveforms — not a pronunciation
    benchmark (no human labels exist yet).
    """
    # Imported here so importing speech.eval never pulls in GPL/Praat unless the
    # smoke harness is actually invoked.
    from speech import fixtures as fx
    from speech import fluency

    builders = [
        ("fluent", fx.fluent_fixture),
        ("disfluent", fx.disfluent_fixture),
        ("single_run", fx.single_run_fixture),
    ]
    results: List[Dict] = []
    tmpdir = tempfile.mkdtemp(prefix="speech_eval_fixtures_")
    try:
        for label, build in builders:
            samples, sr, truth = build()
            path = os.path.join(tmpdir, f"{label}.wav")
            fx.write_wav(path, samples, sr)
            feats = fluency.extract(path)
            results.append({
                "label": label,
                "true_syllable_count": truth.syllable_count,
                "extracted_syllable_count": feats["syllable_count"],
                "syllable_abs_error": abs(feats["syllable_count"] - truth.syllable_count),
                "true_silent_pauses": truth.silent_pauses,
                "extracted_silent_pauses": feats["silent_pauses"],
                "true_runs": list(truth.runs),
                "extracted_runs": list(feats["runs"]),
            })
    finally:
        for name in os.listdir(tmpdir):
            try:
                os.remove(os.path.join(tmpdir, name))
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass
    return results
