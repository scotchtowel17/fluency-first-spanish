"""Honest dashboard / Open Learner Model (methodology 6.7; adaptive-layer D).

Renders MEASURED competence: can-do milestones, CEFR estimate, lexical coverage,
utterance-fluency, hours toward the FSI roadmap, and an anti-gaming triangulation
panel (accuracy / comprehension / fluency / mastery move independently; no single
proxy gates progress — 0.5). Divergence and wheel-spinning surface as flags.
"""
from __future__ import annotations

from typing import List

from app.api.schemas import (
    CanDoView,
    DashboardResponse,
    FluencyView,
    KCMasteryView,
    TriangulationView,
)
from app.contracts import Curriculum, KCType, LearnerModelState, WHEEL_SPIN_THRESHOLD
from app.data.frequency_es import RANK, coverage_for_known_lemmas, lemmatize
from app.eval import divergence
from app.onboarding.needs import proximal_goal_for


def _known_lemmas(learner: LearnerModelState, curriculum: Curriculum) -> set:
    """Lemmas the learner has mastered (for the coverage estimate)."""
    known = set()
    for kc_id in learner.mastered_kcs():
        kc = curriculum.kcs.get(kc_id)
        if kc is None or kc.frequency_rank is None:
            continue
        lemma = lemmatize(kc.label.split()[0]) if kc.label else None
        if lemma and lemma in RANK:
            known.add(lemma)
        elif kc.label and kc.label in RANK:
            known.add(kc.label)
    return known


def build_dashboard(learner: LearnerModelState, curriculum: Curriculum) -> DashboardResponse:
    fluency = FluencyView(
        articulation_rate=learner.fluency.articulation_rate,
        mean_length_of_run=learner.fluency.mean_length_of_run,
        mid_clause_pause_ratio=learner.fluency.mid_clause_pause_ratio,
        silent_pause_ratio=learner.fluency.silent_pause_ratio,
        filled_pause_ratio=learner.fluency.filled_pause_ratio,
        repair_rate=learner.fluency.repair_rate,
    )

    coverage = coverage_for_known_lemmas(_known_lemmas(learner, curriculum))

    # can-dos prioritized by needs analysis (fall back to all functional KCs)
    target = learner.needs.target_can_dos or [
        kc.id for kc in curriculum.kcs.values() if kc.kc_type == KCType.CAN_DO_FUNCTION
    ]
    can_dos: List[CanDoView] = []
    for kc_id in target:
        kc = curriculum.kcs.get(kc_id)
        if kc is None:
            continue
        st = learner.can_dos.get(kc_id)
        can_dos.append(CanDoView(kc_id=kc_id, label=kc.label, achieved=bool(st and st.achieved)))

    # per-KC mastery bars (only KCs the learner has actually encountered)
    kc_mastery: List[KCMasteryView] = []
    for kc_id, st in learner.bkt.items():
        kc = curriculum.kcs.get(kc_id)
        if kc is None:
            continue
        kc_mastery.append(KCMasteryView(kc_id=kc_id, label=kc.label,
                                        p_mastery=round(st.p_mastery, 3), mastered=st.mastered))
    kc_mastery.sort(key=lambda k: (-k.p_mastery, k.kc_id))
    kc_mastered = sum(1 for k in kc_mastery if k.mastered)

    # triangulation (0.5): independent signals, cross-checked
    accuracy = learner.rolling_accuracy.mean() or 0.0
    comprehension = learner.rolling_comprehension.mean() or 0.0

    # flags: divergence (speed up + accuracy down) and wheel-spinning
    flags: List[str] = []
    # Compare speed vs accuracy on ONE paired timeline (each production sample
    # recorded (articulation_rate, accuracy_snapshot) together) — not two lists
    # of different lengths/cadences.
    speed_series = [p[0] for p in learner.fluency_accuracy_pairs]
    acc_series = [p[1] for p in learner.fluency_accuracy_pairs]
    if divergence(speed_series, acc_series):
        flags.append("Articulation rate rose while accuracy fell — flagged as metric divergence, "
                     "NOT counted as progress (Goodhart guard, 0.5).")
    spinning = [kc_id for kc_id, st in learner.bkt.items()
                if (not st.mastered) and st.consecutive_unmastered >= WHEEL_SPIN_THRESHOLD]
    if spinning:
        flags.append(f"Wheel-spinning on {len(spinning)} KC(s) (≥{WHEEL_SPIN_THRESHOLD} unmastered attempts) "
                     "— these need re-teaching or a prerequisite drop, not more of the same.")

    cefr = learner.placement.estimated_cefr.value if learner.placement else "A1"
    distal = learner.needs.ideal_l2_self or "Build a vivid picture of yourself speaking Spanish."

    return DashboardResponse(
        cefr_estimate=cefr,
        coverage_pct=round(coverage, 4),
        fluency=fluency,
        learning_hours=round(learner.learning_minutes / 60.0, 2),
        input_hours=round(learner.input_minutes / 60.0, 2),
        can_dos=can_dos,
        kc_mastery=kc_mastery,
        kc_mastered=kc_mastered,
        kc_total=len(kc_mastery),
        triangulation=TriangulationView(accuracy=round(accuracy, 3), comprehension=round(comprehension, 3)),
        flags=flags,
        proximal_goal=proximal_goal_for(learner.needs, curriculum),
        distal_goal=distal,
    )
