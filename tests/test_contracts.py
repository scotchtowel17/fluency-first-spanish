"""Workstream A verification: contracts validate, graph is acyclic, the ~50-KC /
~200-item fixture round-trips, and the coverage model behaves sensibly.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.contracts import (
    BKTParams,
    Curriculum,
    Direction,
    Item,
    ItemType,
    KCType,
    Skill,
)
from app.data import build_curriculum
from app.data.frequency_es import (
    coverage_for_known_lemmas,
    cumulative_coverage,
    text_coverage,
)


def test_fixture_sizes():
    curr, items = build_curriculum()
    assert len(curr.kcs) >= 50, f"expected >=50 KCs, got {len(curr.kcs)}"
    assert len(items) >= 200, f"expected >=200 items, got {len(items)}"


def test_all_kc_types_present():
    curr, _ = build_curriculum()
    present = {kc.kc_type for kc in curr.kcs.values()}
    for t in (KCType.LEXEME, KCType.CHUNK, KCType.CONSTRUCTION, KCType.VERB_FORM,
              KCType.CAN_DO_FUNCTION, KCType.PHONOLOGICAL_CONTRAST):
        assert t in present, f"missing KC family {t}"


def test_prereq_graph_acyclic_and_topo_sortable():
    curr, _ = build_curriculum()
    # Construction succeeded => acyclic (validator runs on construction). Confirm topo.
    order = curr.prereq_graph.topo_order()
    assert len(order) == len(curr.kcs)
    # ser/estar must precede preterite which must precede the aspect contrast (3.5)
    pos = {k: i for i, k in enumerate(order)}
    assert pos["con.ser_estar"] < pos["con.preterite"] < pos["con.pret_imp_contrast"]


def test_qmatrix_round_trips_with_items():
    curr, items = build_curriculum()
    for item in items.values():
        kcs = curr.q_matrix.kcs_for_item(item.id)
        assert set(kcs.keys()) == set(item.kc_ids)
        assert abs(sum(kcs.values()) - 1.0) < 1e-6  # weights sum to 1


def test_curriculum_cross_refs_validate():
    curr, items = build_curriculum()
    # Re-validate by reconstructing the model from dumped JSON (full serialize round-trip).
    dumped = curr.model_dump()
    Curriculum.model_validate(dumped)


def test_items_serialize_round_trip():
    _, items = build_curriculum()
    for item in items.values():
        Item.model_validate(item.model_dump())


def test_productive_direction_is_default_for_active_items():
    _, items = build_curriculum()
    # every PRODUCTIVE_RECALL / ELICITED_PRODUCTION item is productive direction (2.3)
    for item in items.values():
        if item.item_type in (ItemType.PRODUCTIVE_RECALL, ItemType.ELICITED_PRODUCTION,
                              ItemType.CLOZE, ItemType.TRANSFORMATION):
            assert item.direction == Direction.PRODUCTIVE


def test_concrete_lexemes_prefer_image_cue():
    curr, items = build_curriculum()
    for item in items.values():
        if item.item_type == ItemType.PRODUCTIVE_RECALL and item.cue is not None:
            kc = curr.kcs.get(item.kc_ids[0])
            if kc and kc.kc_type == KCType.LEXEME and kc.is_concrete:
                assert item.cue.cue_type.value == "image", f"{item.id} concrete lexeme should use image cue (2.10)"


def test_bkt_degeneracy_guard_rejects_bad_params():
    with pytest.raises(ValidationError):
        BKTParams(p_guess=0.35)  # > 0.30 bound
    with pytest.raises(ValidationError):
        BKTParams(p_slip=0.2)  # > 0.10 bound


def test_receptive_direction_rejected_for_productive_item():
    with pytest.raises(ValidationError):
        Item(id="item.bad", item_type=ItemType.PRODUCTIVE_RECALL, kc_ids=["lex.casa"],
             skill=Skill.SPEAKING, direction=Direction.RECEPTIVE, prompt="x")


def test_llm_content_not_servable_until_validated():
    raw = Item(id="item.raw", item_type=ItemType.PRODUCTIVE_RECALL, kc_ids=["lex.casa"],
               skill=Skill.SPEAKING, prompt="x", source="llm_generated")
    assert raw.is_servable is False  # adaptive-layer D/E gate
    validated = raw.model_copy(update={"source": "llm_validated"})
    assert validated.is_servable is True


def test_coverage_model_monotonic_and_anchored():
    # monotonic non-decreasing
    prev = -1.0
    for n in (0, 1, 100, 250, 750, 1000, 2000, 3000, 5000):
        c = cumulative_coverage(n)
        assert c >= prev
        prev = c
    # anchored near the published Davies oral figures (2.4)
    assert abs(cumulative_coverage(1000) - 0.878) < 1e-6
    assert abs(cumulative_coverage(2000) - 0.927) < 1e-6


def test_text_coverage_detects_out_of_band():
    known = {"el", "perro", "ser", "grande"}
    cov, oob = text_coverage("El perro es grande.", known)
    assert cov == 1.0 and oob == []
    cov2, oob2 = text_coverage("El perro es extraordinariamente filosófico.", known)
    assert cov2 < 1.0
    assert any(t in oob2 for t in ("extraordinariamente", "filosófico"))


def test_coverage_for_known_lemmas_increases_with_vocab():
    small = coverage_for_known_lemmas({"el", "de", "que"})
    big = coverage_for_known_lemmas({"el", "de", "que", "ser", "estar", "tener", "hacer", "ir"})
    assert big > small
