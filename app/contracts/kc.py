"""Knowledge components, the Q-matrix, and the prerequisite graph.

This is the domain model the adaptive layer is built on (adaptive-layer A): a KC
schema spanning lexemes, constructions, can-do functions and phonological
contrasts, a Q-matrix mapping items -> KCs (multi-skill, PFA-friendly), and an
explicit, ACYCLIC prerequisite graph used by the sequencing policy to constrain
what may be offered next (Knowledge Space Theory; ALEKS outer-fringe — adaptive-layer B).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set

from pydantic import BaseModel, Field, model_validator

from .enums import CEFRLevel, Dialect, Domain, Formality, KCType, Skill


class BKTParams(BaseModel):
    """Per-KC Bayesian Knowledge Tracing parameters (Corbett & Anderson).

    Guess/slip are constrained to avoid model degeneracy (adaptive-layer A):
    P(G) < 0.30 and P(S) < 0.10 are the original Corbett & Anderson bounds, which
    the methodology goal pins as hard requirements. These bounds are *enforced* here.
    """

    model_config = {"frozen": False}

    p_init: float = Field(0.15, ge=0.0, le=1.0, description="prior P(L0): probability KC already known")
    p_learn: float = Field(0.20, ge=0.0, le=1.0, description="P(T): transition (learn) rate per opportunity")
    p_guess: float = Field(0.20, ge=0.0, lt=0.30, description="P(G): correct-while-unlearned; < 0.30 (Corbett & Anderson)")
    p_slip: float = Field(0.08, ge=0.0, lt=0.10, description="P(S): incorrect-while-learned; < 0.10 (Corbett & Anderson)")

    @model_validator(mode="after")
    def _guard_degeneracy(self) -> "BKTParams":
        # Beck's stronger constraint P(G)+P(S) < 1 holds trivially under the bounds
        # above, but we assert it to document intent and catch future loosening.
        if self.p_guess + self.p_slip >= 1.0:
            raise ValueError("BKT degeneracy guard: P(G)+P(S) must be < 1")
        return self


class PhonologyInfo(BaseModel):
    """Extra fields for PHONOLOGICAL_CONTRAST KCs (HVPT perception, 3.3)."""

    contrast: str = Field(..., description="e.g. 'tap /ɾ/ vs trill /r/'")
    minimal_pairs: List[List[str]] = Field(default_factory=list, description="e.g. [['pero','perro'], ['caro','carro']]")
    articulation_note: str = ""  # explicit articulatory instruction (production side, 3.3)


class KnowledgeComponent(BaseModel):
    """A single trackable unit of knowledge.

    `frequency_rank` orders lexemes/chunks/verb-forms by corpus frequency (Davies;
    methodology 2.4). For non-lexical KCs it may be None. `default_bkt` seeds the
    per-learner BKT state at cold start (population prior — adaptive-layer cold-start).
    """

    id: str = Field(..., pattern=r"^[a-z]+\.[a-z0-9_áéíóúñü]+$", description="namespaced id, e.g. 'lex.tener', 'con.ser_estar'")
    kc_type: KCType
    label: str = Field(..., description="canonical Spanish form or function name")
    gloss_en: Optional[str] = Field(None, description="English gloss; for abstract items only as a cue (7.8)")
    frequency_rank: Optional[int] = Field(None, ge=1, description="Davies frequency rank for lexical KCs (2.4)")
    cefr_level: CEFRLevel = CEFRLevel.A1
    skills: List[Skill] = Field(default_factory=lambda: [Skill.SPEAKING])
    dialect: Optional[Dialect] = None  # None = pan-dialectal
    domains: List[Domain] = Field(default_factory=lambda: [Domain.GENERAL])
    target_formality: Optional[Formality] = None  # for register-bearing items (4.8)
    is_concrete: bool = Field(False, description="if True, prefer image meaning cue (2.10)")
    default_bkt: BKTParams = Field(default_factory=BKTParams)
    phonology: Optional[PhonologyInfo] = None
    notes: str = ""

    @model_validator(mode="after")
    def _coherence(self) -> "KnowledgeComponent":
        if self.kc_type == KCType.PHONOLOGICAL_CONTRAST and self.phonology is None:
            raise ValueError(f"{self.id}: PHONOLOGICAL_CONTRAST KC requires phonology info")
        if self.kc_type in (KCType.LEXEME, KCType.CHUNK, KCType.VERB_FORM) and self.frequency_rank is None:
            raise ValueError(f"{self.id}: lexical KC requires frequency_rank (frequency sequencing, 2.4)")
        return self


class QMatrix(BaseModel):
    """Maps item id -> the KC ids it exercises (with optional weights).

    Multi-skill items are allowed (Performance Factors Analysis is natural over
    these — adaptive-layer A). Each KC update on an attempt is weighted.
    """

    mapping: Dict[str, Dict[str, float]] = Field(
        default_factory=dict,
        description="item_id -> {kc_id: weight in (0,1]}",
    )

    def kcs_for_item(self, item_id: str) -> Dict[str, float]:
        return self.mapping.get(item_id, {})

    def items_for_kc(self, kc_id: str) -> List[str]:
        return [iid for iid, kcs in self.mapping.items() if kc_id in kcs]

    def add(self, item_id: str, kc_weights: Dict[str, float]) -> None:
        for w in kc_weights.values():
            if not (0.0 < w <= 1.0):
                raise ValueError("Q-matrix weights must be in (0, 1]")
        self.mapping[item_id] = dict(kc_weights)


class PrerequisiteGraph(BaseModel):
    """Directed prerequisite graph over KC ids. MUST be acyclic.

    Edge (a -> b) means 'a is a prerequisite of b'. The sequencing policy uses
    `outer_fringe` to offer only KCs whose prerequisites are mastered — the
    ALEKS 'ready to learn' set (adaptive-layer B).
    """

    nodes: List[str] = Field(default_factory=list)
    # adjacency: kc_id -> list of KCs that REQUIRE it (its dependents)
    edges: Dict[str, List[str]] = Field(default_factory=dict, description="prereq_id -> [dependent_id, ...]")

    @model_validator(mode="after")
    def _validate_acyclic_and_closed(self) -> "PrerequisiteGraph":
        node_set = set(self.nodes)
        for src, dests in self.edges.items():
            if src not in node_set:
                raise ValueError(f"prereq graph edge source '{src}' not in nodes")
            for d in dests:
                if d not in node_set:
                    raise ValueError(f"prereq graph edge dest '{d}' not in nodes")
        cycle = self._find_cycle()
        if cycle is not None:
            raise ValueError(f"prerequisite graph must be acyclic; cycle: {' -> '.join(cycle)}")
        return self

    def _find_cycle(self) -> Optional[List[str]]:
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {n: WHITE for n in self.nodes}
        stack: List[str] = []

        def dfs(u: str) -> Optional[List[str]]:
            color[u] = GRAY
            stack.append(u)
            for v in self.edges.get(u, []):
                if color[v] == GRAY:
                    idx = stack.index(v)
                    return stack[idx:] + [v]
                if color[v] == WHITE:
                    found = dfs(v)
                    if found:
                        return found
            color[u] = BLACK
            stack.pop()
            return None

        for n in self.nodes:
            if color[n] == WHITE:
                found = dfs(n)
                if found:
                    return found
        return None

    def prerequisites_of(self, kc_id: str) -> Set[str]:
        """Direct prerequisites of a KC (sources of edges pointing at it)."""
        return {src for src, dests in self.edges.items() if kc_id in dests}

    def topo_order(self) -> List[str]:
        """Kahn's algorithm; deterministic (sorted) tie-breaking."""
        indeg = {n: 0 for n in self.nodes}
        for src, dests in self.edges.items():
            for d in dests:
                indeg[d] += 1
        ready = sorted([n for n, d in indeg.items() if d == 0])
        order: List[str] = []
        while ready:
            n = ready.pop(0)
            order.append(n)
            for m in self.edges.get(n, []):
                indeg[m] -= 1
                if indeg[m] == 0:
                    ready.append(m)
                    ready.sort()
        if len(order) != len(self.nodes):
            raise ValueError("topo_order called on cyclic graph")
        return order

    def outer_fringe(self, mastered: Set[str]) -> List[str]:
        """KCs not yet mastered whose every prerequisite IS mastered (ALEKS outer
        fringe / 'ready to learn' — adaptive-layer B). Deterministic ordering."""
        fringe = []
        for n in self.nodes:
            if n in mastered:
                continue
            if self.prerequisites_of(n).issubset(mastered):
                fringe.append(n)
        return sorted(fringe)


class Curriculum(BaseModel):
    """Bundles the KC catalogue, Q-matrix, and prerequisite graph into one object
    every downstream workstream loads. Validates cross-references."""

    kcs: Dict[str, KnowledgeComponent] = Field(default_factory=dict)
    q_matrix: QMatrix = Field(default_factory=QMatrix)
    prereq_graph: PrerequisiteGraph = Field(default_factory=PrerequisiteGraph)

    @model_validator(mode="after")
    def _cross_refs(self) -> "Curriculum":
        kc_ids = set(self.kcs.keys())
        for n in self.prereq_graph.nodes:
            if n not in kc_ids:
                raise ValueError(f"prereq graph node '{n}' has no KnowledgeComponent")
        for item_id, kcs in self.q_matrix.mapping.items():
            for kc_id in kcs:
                if kc_id not in kc_ids:
                    raise ValueError(f"Q-matrix item '{item_id}' references unknown KC '{kc_id}'")
        return self

    def frequency_ordered_lexemes(self) -> List[KnowledgeComponent]:
        lex = [k for k in self.kcs.values() if k.frequency_rank is not None]
        return sorted(lex, key=lambda k: k.frequency_rank)  # type: ignore[arg-type]
