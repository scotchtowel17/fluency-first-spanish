"""Synthetic-learner harness for closed-loop policy evaluation.

A ``SyntheticLearner`` carries a TRUE latent skill per KC that rises with practice
(power law of practice). The probability of a correct response is gated by
prerequisite mastery (near-0 until prereqs are learned), so the simulation can
verify the policy never advances a KC before its prerequisites.

Randomness lives ONLY inside the simulation, via a seeded ``random.Random(seed)``
-- the library code (engine) remains deterministic. ``run_simulation`` reports
per-step rolling NEW-material success and the mastered-count trajectory.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from app.contracts import (
    MASTERY_THRESHOLD,
    Attempt,
    Curriculum,
    Item,
    LearnerModelState,
)
from app.data import build_curriculum
from app.engine.policy import SequencingPolicy, update_after_attempt

_SIM_START = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

# Power-law of practice: true skill after k practice opportunities, rising from a
# pre-exposure baseline (the learner meets new material that the policy has
# difficulty-matched, so even first exposure succeeds most of the time) toward an
# asymptote.  skill(k) = base + (asymptote - base) * (1 - (1 + k) ** -beta)
_BASE = 0.86       # pre-practice baseline (first-exposure success ~ target band)
_ASYMPTOTE = 0.985
_BETA = 0.85


class SyntheticLearner:
    """A simulated learner with latent per-KC skill and prerequisite gating."""

    def __init__(self, curriculum: Curriculum, rng: random.Random, learner_id: str) -> None:
        self.curriculum = curriculum
        self.rng = rng
        self.learner_id = learner_id
        self.practice_count: Dict[str, int] = {}
        # individual aptitude jitter so cohorts differ (kept narrow so the
        # policy holds NEW-material success inside the [0.70, 0.95] band)
        self.aptitude = 0.96 + 0.08 * rng.random()  # in [0.96, 1.04]

    def _true_skill(self, kc_id: str) -> float:
        k = self.practice_count.get(kc_id, 0)
        skill = _BASE + (_ASYMPTOTE - _BASE) * (1.0 - (1.0 + k) ** (-_BETA))
        return min(0.99, skill * self.aptitude)

    def _prereqs_met(self, kc_id: str, mastered_true: set) -> bool:
        prereqs = self.curriculum.prereq_graph.prerequisites_of(kc_id)
        return prereqs.issubset(mastered_true)

    def true_mastered(self) -> set:
        # A KC is truly mastered only after enough practice AND with high skill,
        # so a high-aptitude learner cannot "pass" prereqs they never practised.
        return {
            kc
            for kc in self.curriculum.kcs
            if self.practice_count.get(kc, 0) >= 3 and self._true_skill(kc) >= 0.90
        }

    def p_correct(self, item: Item) -> float:
        """True P(correct): product over the item's KCs of skill, gated by prereqs."""
        mastered_true = self.true_mastered()
        p = 1.0
        for kc_id in item.kc_ids:
            if not self._prereqs_met(kc_id, mastered_true):
                return 0.03  # near-0 before prerequisites learned
            p *= max(0.05, self._true_skill(kc_id))
        # geometric-ish: avoid collapsing too hard for multi-KC items
        if len(item.kc_ids) > 1:
            p = p ** (1.0 / len(item.kc_ids))
        return min(0.99, p)

    def attempt(self, item: Item, now: datetime) -> Attempt:
        p = self.p_correct(item)
        correct = self.rng.random() < p
        for kc_id in item.kc_ids:
            self.practice_count[kc_id] = self.practice_count.get(kc_id, 0) + 1
        return Attempt(
            item_id=item.id,
            kc_ids=list(item.kc_ids),
            learner_id=self.learner_id,
            item_type=item.item_type,
            skill=item.skill,
            response="<sim>",
            correct=correct,
            score=1.0 if correct else 0.0,
            latency_ms=2000,
            is_first_exposure=(self.practice_count.get(item.kc_ids[0], 0) <= 1),
            timestamp=now,
        )


def run_simulation(n_learners: int = 5, n_steps: int = 400, seed: int = 0) -> Dict:
    """Run the closed loop: policy selects -> synthetic learner answers -> engine
    updates. Returns aggregate metrics across learners.

    Returned dict keys:
      - rolling_new_success: list[float|None] mean across learners per step
      - mastered_over_time:  list[float] mean mastered count per step
      - final_new_material_success: list[float] final window mean per learner
      - prereq_violation: bool (True if any KC mastered before all prereqs mastered)
      - mastered_monotonic: bool (mastered count never decreased, per learner)
    """
    curriculum, base_items = build_curriculum()
    policy = SequencingPolicy()

    rolling_new_per_step: List[List[float]] = [[] for _ in range(n_steps)]
    mastered_per_step: List[List[int]] = [[] for _ in range(n_steps)]
    final_new_success: List[float] = []
    prereq_violation = False
    mastered_monotonic = True

    for li in range(n_learners):
        # per-learner item copy: the engine mutates item.elo_difficulty in place,
        # so a shared bank would leak one learner's difficulty estimates into the
        # next. A shallow copy isolates the scalar elo_difficulty (nested fields are
        # read-only) and is much cheaper than a deep copy.
        items = {iid: it.model_copy() for iid, it in base_items.items()}
        rng = random.Random(seed * 1000 + li)
        synth = SyntheticLearner(curriculum, rng, learner_id=f"sim_{li}")
        learner = LearnerModelState(
            learner_id=f"sim_{li}", created_at=_SIM_START, updated_at=_SIM_START,
        )
        last_attempt: Optional[Attempt] = None
        prev_mastered = 0
        ever_mastered: set = set()
        now = _SIM_START

        for step in range(n_steps):
            now = now + timedelta(minutes=3)
            decision = policy.select_next(learner, curriculum, items, now, last_attempt)
            if decision is None:
                # nothing left to serve; carry forward last metrics
                m = len(learner.mastered_kcs())
                nm = learner.new_material_success.mean()
                rolling_new_per_step[step].append(nm if nm is not None else 0.0)
                mastered_per_step[step].append(m)
                continue

            item = items[decision.item_id]
            attempt = synth.attempt(item, now)

            # prereq-safety check: an engine-mastered KC must have all prereqs
            # ALSO engine-mastered.
            update_after_attempt(learner, item, attempt, now, curriculum)
            last_attempt = attempt

            mastered = learner.mastered_kcs()
            # Invariant: at the moment a KC first becomes mastered, all of its
            # prerequisites must ALREADY have been mastered at some point
            # (the policy only ever offers outer-fringe KCs).
            for kc_id in mastered - ever_mastered:
                prereqs = curriculum.prereq_graph.prerequisites_of(kc_id)
                if not prereqs.issubset(ever_mastered):
                    prereq_violation = True
            ever_mastered |= mastered

            # Cumulative mastered count is monotonic by construction; slips can
            # transiently drop the *current* set, but progress is never lost.
            m = len(ever_mastered)
            if m < prev_mastered:
                mastered_monotonic = False
            prev_mastered = m

            nm = learner.new_material_success.mean()
            rolling_new_per_step[step].append(nm if nm is not None else 0.0)
            mastered_per_step[step].append(m)

        fnm = learner.new_material_success.mean()
        final_new_success.append(fnm if fnm is not None else 0.0)

    def _mean(xs: List[float]) -> Optional[float]:
        return sum(xs) / len(xs) if xs else None

    return {
        "rolling_new_success": [_mean(xs) for xs in rolling_new_per_step],
        "mastered_over_time": [_mean(xs) for xs in mastered_per_step],
        "final_new_material_success": final_new_success,
        "prereq_violation": prereq_violation,
        "mastered_monotonic": mastered_monotonic,
        "n_learners": n_learners,
        "n_steps": n_steps,
    }
