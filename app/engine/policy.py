"""Deterministic sequencing policy (adaptive-layer B) + the engine write path.

The policy NEVER consults an LLM. It selects the next item with three priorities:

  1. DUE REVIEWS first: among KCs whose (non-NEW) FSRS card ``is_due(now)``, pick
     the most overdue (largest ``now - due``), tie-broken by kc id. Serve a
     productive item for that KC.
  2. SLIP handling: if the learner's most recent attempt was a slip (a miss on an
     already-mastered KC), re-serve that exact item as a light 'slip_reprompt'
     (NOT a re-teach) -- but only if no review is actually due (reviews are time-
     critical). [Implemented as priority 1.5: see ``select_next``.]
  3. NEW material: candidate KCs come from
     ``prereq_graph.outer_fringe(mastered)`` filtered to those with a servable
     item. Among candidate ITEMS we choose the one whose predicted success is
     CLOSEST to ``TARGET_SUCCESS_RATE`` (~0.85). Predicted success blends BKT
     ``p_correct`` with the Elo expected score (vs ``item.elo_difficulty``). Among
     KCs we prefer the one whose ``p_mastery`` is closest to ``MASTERY_THRESHOLD``
     without exceeding it (MATHia gentle slope). A difficulty-step cap (DDA)
     prevents abrupt jumps versus the last served item.

The write path ``update_after_attempt`` updates BKT + FSRS + Elo + rolling
windows + can-do/triangulation and returns the emitted Events.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

from app.contracts import (
    MASTERY_THRESHOLD,
    TARGET_SUCCESS_RATE,
    WHEEL_SPIN_THRESHOLD,
    Attempt,
    BKTParams,
    BKTState,
    CanDoStatus,
    Curriculum,
    Direction,
    Event,
    EventType,
    Item,
    KCType,
    LearnerModelState,
    Rating,
)
from app.engine import bkt as bkt_mod
from app.engine import elo as elo_mod
from app.engine import fsrs as fsrs_mod

# Max allowed jump in item elo_difficulty vs the last served item (DDA cap). A
# candidate exceeding this is de-prioritised (kept only as a fallback).
DIFFICULTY_STEP_CAP: float = 150.0

# How strongly the Elo expected score is blended with the BKT prediction.
_ELO_BLEND: float = 0.35


@dataclass
class Decision:
    item_id: str
    kind: str  # 'review' | 'new' | 'slip_reprompt'
    reason: str
    kc_id: str
    predicted_success: Optional[float] = None


def _servable_productive_items_for_kc(kc_id: str, curriculum: Curriculum, items: Dict[str, Item]) -> List[Item]:
    out = []
    for iid in curriculum.q_matrix.items_for_kc(kc_id):
        item = items.get(iid)
        if item is None or not item.is_servable:
            continue
        if item.direction == Direction.PRODUCTIVE:
            out.append(item)
    return sorted(out, key=lambda it: it.id)


def _servable_items_for_kc(kc_id: str, curriculum: Curriculum, items: Dict[str, Item]) -> List[Item]:
    out = [items[iid] for iid in curriculum.q_matrix.items_for_kc(kc_id)
           if iid in items and items[iid].is_servable]
    return sorted(out, key=lambda it: it.id)


def predicted_success(
    learner: LearnerModelState,
    item: Item,
    kc_id: str,
    curriculum: Curriculum,
) -> float:
    """Blend BKT p_correct for the KC with the Elo expected score for the item."""
    kc = curriculum.kcs.get(kc_id)
    params = kc.default_bkt if kc is not None else BKTParams()
    st = learner.bkt.get(kc_id)
    p_mastery = st.p_mastery if st is not None else params.p_init
    p_bkt = bkt_mod.p_correct(p_mastery, st.params if st is not None else params)
    p_elo = elo_mod.expected_score(learner.elo.ability, item.elo_difficulty)
    return (1.0 - _ELO_BLEND) * p_bkt + _ELO_BLEND * p_elo


def _last_served_difficulty(learner: LearnerModelState, items: Dict[str, Item]) -> Optional[float]:
    # Persisted on the learner by update_after_attempt; enables the DDA step-cap.
    return getattr(learner, "last_served_difficulty", None)


class SequencingPolicy:
    """Stateless, deterministic next-item selector."""

    def __init__(self, difficulty_step_cap: float = DIFFICULTY_STEP_CAP) -> None:
        self.difficulty_step_cap = difficulty_step_cap

    # -- priority 1: due reviews ------------------------------------------- #
    def _due_review(
        self, learner: LearnerModelState, curriculum: Curriculum, items: Dict[str, Item], now: datetime
    ) -> Optional[Decision]:
        candidates = []
        for kc_id, card in learner.cards.items():
            if card.state.name == "NEW":
                continue
            if card.due is None:
                continue
            if card.is_due(now):
                overdue = (now - card.due).total_seconds()
                candidates.append((overdue, kc_id, card))
        if not candidates:
            return None
        # most overdue first, then by kc id
        candidates.sort(key=lambda t: (-t[0], t[1]))
        _, kc_id, _ = candidates[0]
        prod = _servable_productive_items_for_kc(kc_id, curriculum, items)
        pool = prod or _servable_items_for_kc(kc_id, curriculum, items)
        if not pool:
            return None
        item = pool[0]
        return Decision(
            item_id=item.id,
            kind="review",
            reason=f"due review for {kc_id} (most overdue)",
            kc_id=kc_id,
            predicted_success=predicted_success(learner, item, kc_id, curriculum),
        )

    # -- priority 1.5: slip reprompt --------------------------------------- #
    def _slip_reprompt(
        self,
        learner: LearnerModelState,
        curriculum: Curriculum,
        items: Dict[str, Item],
        last_attempt: Optional[Attempt],
    ) -> Optional[Decision]:
        if last_attempt is None or not last_attempt.was_slip:
            return None
        item = items.get(last_attempt.item_id)
        if item is None or not item.is_servable:
            return None
        kc_id = item.kc_ids[0]
        # prefer the slipped KC if it is among the item's KCs
        for k in item.kc_ids:
            st = learner.bkt.get(k)
            if st is not None and st.mastered:
                kc_id = k
                break
        return Decision(
            item_id=item.id,
            kind="slip_reprompt",
            reason=f"light reprompt after slip on {kc_id}",
            kc_id=kc_id,
            predicted_success=predicted_success(learner, item, kc_id, curriculum),
        )

    # -- priority 2: new material ------------------------------------------ #
    def _new_material(
        self, learner: LearnerModelState, curriculum: Curriculum, items: Dict[str, Item]
    ) -> Optional[Decision]:
        mastered = learner.mastered_kcs()
        fringe = curriculum.prereq_graph.outer_fringe(mastered)

        last_diff = _last_served_difficulty(learner, items)

        scored = []  # (capped, kc_key, dist, receptive, item_id, item, kc_id, pred)
        for kc_id in fringe:
            st = learner.bkt.get(kc_id)
            # Productive-direction DEFAULT (methodology 2.3): once a KC has been seen,
            # only productive items are eligible. Receptive is allowed solely as the
            # first-exposure scaffold (2.2), and as a last-resort fallback if no
            # productive item exists for the KC.
            first_exposure = st is None or st.opportunities == 0
            if first_exposure:
                pool = _servable_items_for_kc(kc_id, curriculum, items)
            else:
                pool = (_servable_productive_items_for_kc(kc_id, curriculum, items)
                        or _servable_items_for_kc(kc_id, curriculum, items))
            if not pool:
                continue
            p_mastery = st.p_mastery if st is not None else (
                curriculum.kcs[kc_id].default_bkt.p_init if kc_id in curriculum.kcs else 0.15
            )
            # MATHia gentle slope: prefer KCs whose mastery is closest to (but not
            # over) threshold. Below-threshold distance; over-threshold deprioritised.
            if p_mastery <= MASTERY_THRESHOLD:
                kc_key = MASTERY_THRESHOLD - p_mastery
            else:
                kc_key = 1.0 + (p_mastery - MASTERY_THRESHOLD)
            for item in pool:
                pred = predicted_success(learner, item, kc_id, curriculum)
                dist = abs(pred - TARGET_SUCCESS_RATE)
                capped = (
                    last_diff is not None
                    and abs(item.elo_difficulty - last_diff) > self.difficulty_step_cap
                )
                receptive = item.direction == Direction.RECEPTIVE  # break ties toward productive
                scored.append((capped, kc_key, dist, receptive, item.id, item, kc_id, pred))
        if not scored:
            return None
        # Order: prefer not-capped, gentle-slope KC, success near target, productive
        # over receptive on ties, then item id (determinism).
        scored.sort(key=lambda t: (t[0], t[1], t[2], t[3], t[4]))
        item, kc_id, pred = scored[0][5], scored[0][6], scored[0][7]
        return Decision(
            item_id=item.id,
            kind="new",
            reason=f"new material for {kc_id}; predicted success {pred:.2f} near target",
            kc_id=kc_id,
            predicted_success=pred,
        )

    # -- public entry point ------------------------------------------------ #
    def select_next(
        self,
        learner: LearnerModelState,
        curriculum: Curriculum,
        items: Dict[str, Item],
        now: datetime,
        last_attempt: Optional[Attempt] = None,
    ) -> Optional[Decision]:
        """Return the next item Decision, or None if nothing is servable."""
        review = self._due_review(learner, curriculum, items, now)
        if review is not None:
            return review
        slip = self._slip_reprompt(learner, curriculum, items, last_attempt)
        if slip is not None:
            return slip
        return self._new_material(learner, curriculum, items)


# --------------------------------------------------------------------------- #
# Write path: update_after_attempt
# --------------------------------------------------------------------------- #

def update_after_attempt(
    learner: LearnerModelState,
    item: Item,
    attempt: Attempt,
    now: datetime,
    curriculum: Optional[Curriculum] = None,
) -> List[Event]:
    """Apply one attempt to the learner model. Mutates ``learner`` in place and
    returns the emitted Events (MASTERY_ADVANCE, SLIP_DETECTED, WHEEL_SPIN_FLAG).

    Updates: BKT (per KC, Q-matrix weighted membership), FSRS (per KC card), Elo
    (joint ability/difficulty against the served item), rolling windows, and
    can-do/triangulation status.
    """
    events: List[Event] = []
    correct = attempt.correct
    score = attempt.score if attempt.score is not None else (1.0 if correct else 0.0)

    kc_ids = list(item.kc_ids)
    # Prerequisite gate: a multi-KC item must NOT let a co-KC advance toward mastery
    # while that co-KC's own prerequisites are unmastered. Only update KCs whose
    # prerequisites are all currently mastered (the fringe target always qualifies).
    mastered_snapshot = learner.mastered_kcs()

    def _prereq_ok(kc_id: str) -> bool:
        if curriculum is None:
            return True
        return curriculum.prereq_graph.prerequisites_of(kc_id).issubset(mastered_snapshot)

    update_kcs = [kc for kc in kc_ids if _prereq_ok(kc)]

    # ---- BKT per KC ---- #
    any_slip = False
    for kc_id in update_kcs:
        params = None
        if curriculum is not None and kc_id in curriculum.kcs:
            params = curriculum.kcs[kc_id].default_bkt
        st = learner.ensure_bkt(kc_id, params)
        pre_mastered = st.mastered
        new_st, tele = bkt_mod.update_bkt(st, correct)
        learner.bkt[kc_id] = new_st
        if tele["was_slip"]:
            any_slip = True
            events.append(Event(
                type=EventType.SLIP_DETECTED,
                learner_id=learner.learner_id,
                timestamp=now,
                payload={"kc_id": kc_id, "item_id": item.id,
                         "pre_mastery": tele["pre_mastery"], "post_mastery": tele["post_mastery"]},
            ))
        if (not pre_mastered) and new_st.mastered:
            events.append(Event(
                type=EventType.MASTERY_ADVANCE,
                learner_id=learner.learner_id,
                timestamp=now,
                payload={"kc_id": kc_id, "post_mastery": new_st.p_mastery},
            ))
        if (not new_st.mastered) and new_st.consecutive_unmastered >= WHEEL_SPIN_THRESHOLD:
            events.append(Event(
                type=EventType.WHEEL_SPIN_FLAG,
                learner_id=learner.learner_id,
                timestamp=now,
                payload={"kc_id": kc_id, "consecutive_unmastered": new_st.consecutive_unmastered},
            ))

    # record pre/post/was_slip on the attempt (first KC, for the log)
    if kc_ids:
        primary = kc_ids[0]
        if primary in learner.bkt:
            attempt.post_mastery = learner.bkt[primary].p_mastery
        attempt.was_slip = any_slip or attempt.was_slip

    # ---- FSRS per KC (same prerequisite gate) ---- #
    rating = fsrs_mod.rating_from_outcome(correct, attempt.latency_ms, item.time_limit_s)
    for kc_id in update_kcs:
        card = learner.ensure_card(kc_id)
        learner.cards[kc_id] = fsrs_mod.review(card, rating, now)

    # ---- Elo joint update (against the served item) ---- #
    n = learner.elo.n_updates
    k_a = elo_mod.uncertainty_k(elo_mod.DEFAULT_K_ABILITY, n)
    k_i = elo_mod.uncertainty_k(elo_mod.DEFAULT_K_ITEM, n)
    prev_ability = learner.elo.ability  # seed per-skill from the PRE-update global ability
    new_ability, new_difficulty = elo_mod.update_pair(
        prev_ability, item.elo_difficulty, score, k_ability=k_a, k_item=k_i
    )
    learner.elo.ability = new_ability
    # per-skill refinement uses its OWN observation count for K, and seeds a
    # first-seen skill from the pre-update global ability with a single step.
    n_skill = learner.elo.n_updates_by_skill.get(item.skill, 0)
    k_a_skill = elo_mod.uncertainty_k(elo_mod.DEFAULT_K_ABILITY, n_skill)
    skill_ability = learner.elo.ability_by_skill.get(item.skill, prev_ability)
    learner.elo.ability_by_skill[item.skill] = skill_ability + k_a_skill * (
        score - elo_mod.expected_score(skill_ability, item.elo_difficulty))
    learner.elo.n_updates_by_skill[item.skill] = n_skill + 1
    learner.elo.n_updates = n + 1
    # difficulty update is reflected back on the item object (engine owns difficulty)
    item.elo_difficulty = new_difficulty
    learner.last_served_difficulty = new_difficulty  # for the DDA step-cap

    # ---- rolling windows / triangulation ---- #
    learner.rolling_accuracy.push(1.0 if correct else 0.0)
    if attempt.is_first_exposure:
        learner.new_material_success.push(1.0 if correct else 0.0)
    if item.item_type.name == "COMPREHENSION_CHECK":
        learner.rolling_comprehension.push(1.0 if correct else 0.0)

    # ---- can-do / triangulation: a CAN_DO_FUNCTION KC demonstrated ---- #
    # Only credit can-dos whose prerequisites are met (same gate as mastery).
    if curriculum is not None:
        for kc_id in update_kcs:
            kc = curriculum.kcs.get(kc_id)
            if kc is not None and kc.kc_type == KCType.CAN_DO_FUNCTION and correct:
                learner.can_dos[kc_id] = CanDoStatus(
                    kc_id=kc_id,
                    achieved=True,
                    evidence=f"functional check item {item.id}",
                    last_demonstrated=now,
                )

    learner.updated_at = now
    return events
