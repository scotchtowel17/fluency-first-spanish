"""Replay + A/B evaluation harness (Workstream F).

The NORTH STAR is DELAYED / TRANSFER learning gain — the change between an EARLY
(pre) and a LATER (post) measurement of elicited-imitation (EI), C-test, and
fluency. Engagement is NEVER the objective; it is computed only as a Goodhart
*guard* so the A/B layer can REJECT an arm that buys engagement without buying
learning (adaptive-layer D; methodology 0.5).

`replay(event_log)` walks MEASUREMENT and ATTEMPT events and returns a metrics dict.
`ABTest` assigns learners to arms by a DETERMINISTIC hash, collects per-arm logs,
and `evaluate()` returns each arm's north-star metrics plus an accept/reject decision.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from app.contracts import Event, EventLog, EventType

# Minimum delayed-gain improvement (absolute, on the composite north-star scale)
# the new arm (B) must beat the control (A) by before we ACCEPT it. A margin, not
# zero, so noise alone never ships a change.
DEFAULT_GAIN_MARGIN: float = 0.01


def _measurement_score(payload: Dict[str, Any]) -> Optional[float]:
    """Composite north-star score from a MEASUREMENT payload.

    Averages whichever of {ei, c_test, fluency} are present. Returns None if none
    are present so a malformed measurement does not skew the gain.
    """
    keys = ("ei", "c_test", "fluency")
    vals = [float(payload[k]) for k in keys if k in payload and payload[k] is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _split_pre_post(measurements: List[Event]):
    """Return (pre_event, post_event) as earliest/latest MEASUREMENT by timestamp."""
    if len(measurements) < 2:
        return None, None
    ordered = sorted(measurements, key=lambda e: e.timestamp)
    return ordered[0], ordered[-1]


def replay(event_log: EventLog, *, include_engagement: bool = False) -> Dict[str, Any]:
    """Replay an EventLog into north-star metrics.

    Returns a dict with:
      delayed_gain     post-minus-pre composite (EI/C-test/fluency) — the north star.
      fluency_delta    post-minus-pre fluency component.
      ei_delta         post-minus-pre EI component.
      c_test_delta     post-minus-pre C-test component.
      rolling_accuracy mean ``score`` across ATTEMPT events (None if no attempts).
      n_attempts       count of ATTEMPT events.
      engagement       sessions / attempts — only when include_engagement=True
                       (the A/B layer requests it to run the Goodhart guard).
    """
    measurements = event_log.of_type(EventType.MEASUREMENT)
    pre, post = _split_pre_post(measurements)

    delayed_gain: Optional[float] = None
    fluency_delta: Optional[float] = None
    ei_delta: Optional[float] = None
    c_test_delta: Optional[float] = None

    if pre is not None and post is not None:
        pre_score = _measurement_score(pre.payload)
        post_score = _measurement_score(post.payload)
        if pre_score is not None and post_score is not None:
            delayed_gain = post_score - pre_score

        def _comp_delta(key: str) -> Optional[float]:
            if key in pre.payload and key in post.payload:
                return float(post.payload[key]) - float(pre.payload[key])
            return None

        fluency_delta = _comp_delta("fluency")
        ei_delta = _comp_delta("ei")
        c_test_delta = _comp_delta("c_test")

    attempts = event_log.of_type(EventType.ATTEMPT)
    n_attempts = len(attempts)
    scores: List[float] = []
    for a in attempts:
        if "score" in a.payload and a.payload["score"] is not None:
            scores.append(float(a.payload["score"]))
        elif "correct" in a.payload and a.payload["correct"] is not None:
            scores.append(1.0 if a.payload["correct"] else 0.0)
    rolling_accuracy = sum(scores) / len(scores) if scores else None

    metrics: Dict[str, Any] = {
        "delayed_gain": delayed_gain,
        "fluency_delta": fluency_delta,
        "ei_delta": ei_delta,
        "c_test_delta": c_test_delta,
        "rolling_accuracy": rolling_accuracy,
        "n_attempts": n_attempts,
    }

    if include_engagement:
        n_sessions = len(event_log.of_type(EventType.SESSION_START))
        # Engagement proxy: sessions per attempt (how often they came back relative to
        # how much work they did). Deliberately a PROXY — never the objective.
        metrics["engagement"] = (n_sessions / n_attempts) if n_attempts else 0.0

    return metrics


class ABTest:
    """Deterministic A/B test with a Goodhart guard.

    Arm A is the control / incumbent; arm B is the new candidate. Learners are
    assigned by a deterministic SHA1 hash of their id, so assignment is stable and
    reproducible (no randomness, no clock). The accept rule: ship B ONLY if its
    delayed_gain beats A's by at least ``gain_margin``. If B merely raises engagement
    while delayed_gain is flat or down, REJECT (the Goodhart guard).
    """

    def __init__(self, gain_margin: float = DEFAULT_GAIN_MARGIN) -> None:
        self.gain_margin = gain_margin
        self._arm_logs: Dict[str, EventLog] = {"A": EventLog(), "B": EventLog()}

    @staticmethod
    def assign(learner_id: str) -> str:
        """Deterministically assign a learner to arm 'A' or 'B' by SHA1 hash."""
        digest = hashlib.sha1(learner_id.encode("utf-8")).hexdigest()
        return "A" if int(digest, 16) % 2 == 0 else "B"

    def add_arm_log(self, arm: str, event_log: EventLog) -> None:
        """Merge an EventLog into the named arm ('A' or 'B')."""
        if arm not in self._arm_logs:
            raise ValueError(f"unknown arm {arm!r}; expected 'A' or 'B'")
        self._arm_logs[arm].events.extend(event_log.events)

    def evaluate(self) -> Dict[str, Any]:
        """Return per-arm north-star metrics and an accept/reject decision.

        decision is 'accept_B' or 'reject_B'. We ACCEPT B only when its delayed_gain
        exceeds A's by >= gain_margin. We explicitly set goodhart_guard_triggered when
        B's engagement rose but its delayed_gain did not clear the margin — the case
        the guard exists to catch.
        """
        metrics_a = replay(self._arm_logs["A"], include_engagement=True)
        metrics_b = replay(self._arm_logs["B"], include_engagement=True)

        gain_a = metrics_a["delayed_gain"]
        gain_b = metrics_b["delayed_gain"]
        eng_a = metrics_a.get("engagement", 0.0)
        eng_b = metrics_b.get("engagement", 0.0)

        # Treat a missing gain as the worst case (cannot prove learning => no ship).
        ga = gain_a if gain_a is not None else float("-inf")
        gb = gain_b if gain_b is not None else float("-inf")

        gain_improves = gb >= ga + self.gain_margin
        engagement_rose = eng_b > eng_a

        decision = "accept_B" if gain_improves else "reject_B"
        # The Goodhart guard fired iff we are rejecting despite higher engagement.
        goodhart_guard_triggered = (not gain_improves) and engagement_rose

        return {
            "A": metrics_a,
            "B": metrics_b,
            "north_star": "delayed_gain",
            "gain_margin": self.gain_margin,
            "delayed_gain_A": gain_a,
            "delayed_gain_B": gain_b,
            "engagement_A": eng_a,
            "engagement_B": eng_b,
            "decision": decision,
            "goodhart_guard_triggered": goodhart_guard_triggered,
        }
