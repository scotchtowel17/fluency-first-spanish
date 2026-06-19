"""Shared enumerations for the Fluency-First Spanish data contracts.

These enums are the controlled vocabulary every workstream codes against. They
encode distinctions the specs treat as load-bearing, e.g. retrieval *direction*
(methodology 2.3), corrective-feedback *type* (4.5 / Lyster & Ranta), and the
four knowledge-component families of the adaptive layer (adaptive-layer A).
"""
from __future__ import annotations

from enum import Enum


class KCType(str, Enum):
    """Knowledge-component families (adaptive-layer A, Q-matrix design).

    LEXEME / CHUNK / CONSTRUCTION / VERB_FORM cover the methodology's lexical and
    morphological targets (1.8, 2.4, 2.6, 2.9); CAN_DO_FUNCTION is the CEFR/ACTFL
    functional unit (7.1); PHONOLOGICAL_CONTRAST is the HVPT/perception target (3.3).
    """

    LEXEME = "lexeme"
    CHUNK = "chunk"  # formulaic multi-word unit (Lewis; Erman & Warren) — 1.8
    CONSTRUCTION = "construction"  # ser/estar, por/para, subjunctive frames — 2.9, 3.5
    VERB_FORM = "verb_form"  # conjugated form as its own retrieval item — 2.6
    CAN_DO_FUNCTION = "can_do_function"  # CEFR functional task — 7.1
    PHONOLOGICAL_CONTRAST = "phonological_contrast"  # /r/-/ɾ/, b/v, vowels — 3.3


class Skill(str, Enum):
    """Four skills; the conversational goal weights listening & speaking (7.5)."""

    LISTENING = "listening"
    SPEAKING = "speaking"
    READING = "reading"
    WRITING = "writing"


class Direction(str, Enum):
    """Retrieval direction (methodology 2.3 — high-leverage, usually built wrong).

    PRODUCTIVE: meaning/image -> produce L2 form (builds productive knowledge).
    RECEPTIVE: L2 -> meaning (builds mainly receptive knowledge; reserve for
    comprehension-only items or first-exposure scaffolding).
    """

    PRODUCTIVE = "productive"
    RECEPTIVE = "receptive"


class CueType(str, Enum):
    """Meaning-cue modality. Image preferred for concrete vocab (2.10); L1 gloss
    reserved for abstract items (7.8). A persistent L1 overlay is forbidden (8.3)."""

    IMAGE = "image"
    L1_GLOSS = "l1_gloss"
    L2_DEFINITION = "l2_definition"
    CONTEXT_SENTENCE = "context_sentence"
    AUDIO = "audio"


class ItemType(str, Enum):
    """Exercise formats. Production-based retrieval is the default (2.2, 2.3);
    recognition-only formats (tap-tile/MCQ) are deliberately absent as primary
    practice (8.3)."""

    PRODUCTIVE_RECALL = "productive_recall"  # cue -> produce L2 (default)
    RECEPTIVE_RECALL = "receptive_recall"  # L2 -> meaning (scaffold / comprehension)
    CLOZE = "cloze"  # fill correct form in context — 2.9
    TRANSFORMATION = "transformation"  # restate in past/subjunctive/negative — 2.9
    ELICITED_PRODUCTION = "elicited_production"  # produce a sentence performing a function
    ELICITED_IMITATION = "elicited_imitation"  # EI placement/measure — 0.3
    C_TEST = "c_test"  # cloze-family proficiency measure — 0.3
    COMPREHENSION_CHECK = "comprehension_check"  # gist/detail after input — 7.7
    SPONTANEOUS_PRODUCTION = "spontaneous_production"  # free, timed output — 1.2, 1.7
    MINIMAL_PAIR = "minimal_pair"  # HVPT perception — 3.3
    DICTATION = "dictation"  # bottom-up listening — 5.2


class CEFRLevel(str, Enum):
    A1 = "A1"
    A2 = "A2"
    B1 = "B1"
    B2 = "B2"
    C1 = "C1"
    C2 = "C2"

    @property
    def ordinal(self) -> int:
        return ["A1", "A2", "B1", "B2", "C1", "C2"].index(self.value)


class Dialect(str, Enum):
    """Primary dialect for production defaults (3.6, 0.4). Listening exposes many."""

    LATAM_GENERAL = "latam_general"
    MEXICAN = "mexican"
    RIOPLATENSE = "rioplatense"  # uses vos
    CARIBBEAN = "caribbean"
    PENINSULAR = "peninsular"  # uses vosotros, distinción


class Formality(str, Enum):
    """tú/usted/vos formality profile from needs analysis (0.4, 4.8)."""

    TU = "tu"
    USTED = "usted"
    BOTH = "both"
    VOS = "vos"


class Domain(str, Enum):
    """Needs-analysis priority domains (0.4) that drive content selection."""

    TRAVEL = "travel"
    FAMILY_HERITAGE = "family_heritage"
    WORK = "work"
    ROMANCE = "romance"
    ACADEMIC = "academic"
    GENERAL = "general"


class ProductionOnset(str, Enum):
    """The silent-period fork (4.6). Default EARLY (Swain/DeKeyser); INPUT_HEAVY is
    an optional first-weeks mode for anxious learners without removing output."""

    EARLY = "early"
    INPUT_HEAVY = "input_heavy"


class CFType(str, Enum):
    """Corrective-feedback types (Lyster & Ranta 1997; methodology 4.5).

    Recasts preserve flow (input-providing); prompts/elicitation push the learner
    to self-correct (output-pushing) and are used for the unit's target forms.
    """

    RECAST = "recast"
    PROMPT = "prompt"
    ELICITATION = "elicitation"
    METALINGUISTIC = "metalinguistic"
    CLARIFICATION_REQUEST = "clarification_request"
    EXPLICIT_CORRECTION = "explicit_correction"
    REPETITION = "repetition"
    NONE = "none"  # no correction this turn (e.g. acceptable variation, flow protected)


class CFTiming(str, Enum):
    """When feedback is delivered (4.5). Free production is never interrupted."""

    IMMEDIATE = "immediate"  # only in controlled-practice where accuracy is the target
    DEFERRED_DEBRIEF = "deferred_debrief"  # post-task focus-on-form phase


class FSRSState(str, Enum):
    NEW = "new"
    LEARNING = "learning"
    REVIEW = "review"
    RELEARNING = "relearning"


class Rating(int, Enum):
    """FSRS grades (Ye / Anki). Derived from correctness + latency, not asked of
    the learner directly in this slice (mapping in engine.fsrs)."""

    AGAIN = 1
    HARD = 2
    GOOD = 3
    EASY = 4


class EventType(str, Enum):
    """Event log vocabulary. The evaluation/Goodhart harness (WS-F) replays these
    to compute delayed-gain and divergence flags (adaptive-layer D, 0.5)."""

    SESSION_START = "session_start"
    SESSION_END = "session_end"
    NEEDS_ANALYSIS_DONE = "needs_analysis_done"
    PLACEMENT_DONE = "placement_done"
    ITEM_SERVED = "item_served"
    ATTEMPT = "attempt"
    MASTERY_ADVANCE = "mastery_advance"  # P(mastery) crossed >= 0.95
    SLIP_DETECTED = "slip_detected"  # miss on a mastered KC (adaptive-layer C)
    WHEEL_SPIN_FLAG = "wheel_spin_flag"  # ~8-10 unmastered attempts
    GAMING_FLAG = "gaming_flag"
    CARELESS_FLAG = "careless_flag"
    DIVERGENCE_FLAG = "divergence_flag"  # rising speed + falling accuracy (0.5)
    INPUT_CONSUMED = "input_consumed"  # graded input minutes
    COMPREHENSION_CHECK = "comprehension_check"
    FLUENCY_SAMPLE = "fluency_sample"
    CF_DELIVERED = "cf_delivered"
    REPRODUCTION = "reproduction"  # modified-output loop closed (4.5)
    CONTENT_REJECTED = "content_rejected"  # validator blocked out-of-band LLM content
    MEASUREMENT = "measurement"  # EI / C-test re-measurement (0.3)
    # --- speech layer ---
    CONSENT_GIVEN = "consent_given"  # voice-recording consent (privacy)
    RECORDING_CAPTURED = "recording_captured"  # learner audio captured
    SPEECH_ANALYZED = "speech_analyzed"  # pipeline produced fluency/pronunciation
    RERECORD = "rerecord"  # modified-output loop: re-recorded after feedback
    AUDIO_DISCARDED = "audio_discarded"  # raw audio dropped, features retained (privacy default)
    FEEDBACK_DEGRADED = "feedback_degraded"  # low ASR confidence -> encouragement + re-record
    PHONEME_GATE_BLOCKED = "phoneme_gate_blocked"  # phoneme scores withheld pending benchmark gate
