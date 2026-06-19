"""ABROCA fairness stub (Workstream F).

ABROCA = Absolute Between-ROC-Area: the absolute area between a baseline subgroup's
ROC curve and another subgroup's ROC curve (Gardner, Brooks & Baker 2019). A larger
value means the model's ranking quality differs more across the two groups — a
fairness-relevant disparity.

STAGE-1 STUB: this is a deliberately small, dependency-free implementation for the
Stage-1 fairness audit. It computes each subgroup's empirical ROC by sweeping the
provided scores as thresholds, then integrates the absolute difference between the
baseline ROC and each other subgroup's ROC over a shared false-positive-rate grid
(trapezoidal). It is functional on toy data and is NOT a production fairness metric:
it does not bootstrap confidence intervals, handle continuous-score calibration, or
correct for sample-size imbalance.
"""
from __future__ import annotations

from typing import Dict, List, Tuple


def _roc_points(records: List[dict]) -> List[Tuple[float, float]]:
    """Empirical ROC as a sorted list of (fpr, tpr) points, anchored at (0,0)-(1,1).

    Each record has ``y_true`` (0/1 observed) and ``score`` (predicted probability).
    """
    pos = [r for r in records if int(r["y_true"]) == 1]
    neg = [r for r in records if int(r["y_true"]) == 0]
    n_pos = len(pos)
    n_neg = len(neg)

    # Degenerate: a group with only one class has an undefined ROC; treat as the
    # chance diagonal so the between-area stays finite.
    if n_pos == 0 or n_neg == 0:
        return [(0.0, 0.0), (1.0, 1.0)]

    # Candidate thresholds: every distinct score, swept high -> low.
    thresholds = sorted({float(r["score"]) for r in records}, reverse=True)

    points = [(0.0, 0.0)]
    for thr in thresholds:
        tp = sum(1 for r in pos if float(r["score"]) >= thr)
        fp = sum(1 for r in neg if float(r["score"]) >= thr)
        points.append((fp / n_neg, tp / n_pos))
    points.append((1.0, 1.0))

    # Sort by fpr (then tpr) so we can interpolate on a shared x-grid.
    points = sorted(set(points))
    return points


def _tpr_at(points: List[Tuple[float, float]], fpr: float) -> float:
    """Linearly interpolate TPR at a given FPR along an ROC point list."""
    # Below first / above last: clamp.
    if fpr <= points[0][0]:
        return points[0][1]
    if fpr >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= fpr <= x1:
            if x1 == x0:
                return max(y0, y1)
            t = (fpr - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return points[-1][1]


def _between_area(
    baseline: List[Tuple[float, float]],
    other: List[Tuple[float, float]],
    n_grid: int = 100,
) -> float:
    """Trapezoidal integral of |TPR_baseline(fpr) - TPR_other(fpr)| over [0,1]."""
    xs = [i / n_grid for i in range(n_grid + 1)]
    diffs = [abs(_tpr_at(baseline, x) - _tpr_at(other, x)) for x in xs]
    area = 0.0
    for (x0, d0), (x1, d1) in zip(zip(xs, diffs), zip(xs[1:], diffs[1:])):
        area += (x1 - x0) * (d0 + d1) / 2.0
    return area


def abroca(records: List[dict], baseline_subgroup) -> Dict[object, float]:
    """Compute ABROCA of each subgroup against ``baseline_subgroup``.

    Args:
      records: list of dicts with keys ``subgroup``, ``y_true`` (0/1 observed), and
               ``score`` (predicted probability).
      baseline_subgroup: the subgroup value to compare every other subgroup against.

    Returns:
      dict {subgroup: abroca_value}. The baseline maps to 0.0 (it is identical to
      itself). Stub for the Stage-1 fairness audit (see module docstring).
    """
    by_group: Dict[object, List[dict]] = {}
    for r in records:
        by_group.setdefault(r["subgroup"], []).append(r)

    if baseline_subgroup not in by_group:
        raise ValueError(
            f"baseline_subgroup {baseline_subgroup!r} not present in records"
        )

    base_roc = _roc_points(by_group[baseline_subgroup])
    out: Dict[object, float] = {}
    for group, recs in by_group.items():
        if group == baseline_subgroup:
            out[group] = 0.0
            continue
        out[group] = _between_area(base_roc, _roc_points(recs))
    return out
