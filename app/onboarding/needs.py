"""Needs analysis (methodology 0.4) + Ideal L2 Self seeding (6.2).

Turns onboarding answers into a NeedsProfile, and selects which CAN_DO_FUNCTION
KCs to prioritize based on the learner's stated domains — so the curriculum
targets real goals rather than a one-size-fits-all sequence.
"""
from __future__ import annotations

from typing import List

from app.contracts import (
    CEFRLevel,
    Curriculum,
    Dialect,
    Domain,
    Formality,
    KCType,
    NeedsProfile,
    ProductionOnset,
)

# Which can-do functions matter most for each domain (drives content emphasis).
_DOMAIN_CANDOS = {
    Domain.TRAVEL: ["func.order_food", "func.ask_directions", "func.make_request"],
    Domain.FAMILY_HERITAGE: ["func.greet_introduce", "func.describe_weekend"],
    Domain.WORK: ["func.make_request", "func.greet_introduce"],
    Domain.ROMANCE: ["func.describe_weekend", "func.greet_introduce"],
    Domain.ACADEMIC: ["func.describe_weekend", "func.make_request"],
    Domain.GENERAL: ["func.greet_introduce", "func.order_food", "func.describe_weekend"],
}


def _safe_enum(enum_cls, value, default):
    try:
        return enum_cls(value)
    except (ValueError, KeyError):
        return default


def build_needs_profile(
    dialect: str,
    formality: str,
    domains: List[str],
    ideal_l2_self: str,
    production_onset: str,
    curriculum: Curriculum,
) -> NeedsProfile:
    dom = [_safe_enum(Domain, d, Domain.GENERAL) for d in (domains or ["general"])]
    # de-dup, keep order
    seen = set()
    dom_ordered = []
    for d in dom:
        if d not in seen:
            seen.add(d)
            dom_ordered.append(d)

    available_funcs = {kc.id for kc in curriculum.kcs.values() if kc.kc_type == KCType.CAN_DO_FUNCTION}
    target_can_dos: List[str] = []
    for d in dom_ordered:
        for kc_id in _DOMAIN_CANDOS.get(d, []):
            if kc_id in available_funcs and kc_id not in target_can_dos:
                target_can_dos.append(kc_id)
    if not target_can_dos:  # fallback to everything
        target_can_dos = sorted(available_funcs)

    return NeedsProfile(
        dialect=_safe_enum(Dialect, dialect, Dialect.LATAM_GENERAL),
        formality=_safe_enum(Formality, formality, Formality.BOTH),
        domains=dom_ordered,
        ideal_l2_self=ideal_l2_self.strip(),
        production_onset=_safe_enum(ProductionOnset, production_onset, ProductionOnset.EARLY),
        target_can_dos=target_can_dos,
    )


def proximal_goal_for(needs: NeedsProfile, curriculum: Curriculum) -> str:
    """A concrete weekly (proximal) goal tied to the learner's first target can-do
    (Locke & Latham; 6.7). Paired with the distal Ideal L2 Self on the dashboard."""
    if needs.target_can_dos:
        kc = curriculum.kcs.get(needs.target_can_dos[0])
        if kc:
            return f"This week: be able to «{kc.label}» — practice it in 3 short sessions."
    return "This week: complete 3 short practice sessions and one speaking task."
