"""Published data contracts (Workstream A).

Every other workstream imports its types from here, e.g.:

    from app.contracts import (
        KnowledgeComponent, Curriculum, Item, Attempt, Event,
        LearnerModelState, FSRSCard, ...
    )

These interfaces are frozen for the slice: downstream code must import them
without modification (the WS-A completion standard).
"""
from __future__ import annotations

from .constants import (
    BKT_MAX_GUESS,
    BKT_MAX_SLIP,
    COVERAGE_MAX,
    COVERAGE_MIN,
    DAVIES_ORAL_COVERAGE,
    DIVERGENCE_ACCURACY_DROP,
    DIVERGENCE_SPEED_RISE,
    FSI_MILESTONES_HOURS,
    FSRS_REQUEST_RETENTION,
    MASTERY_THRESHOLD,
    SUCCESS_BAND_HIGH,
    SUCCESS_BAND_LOW,
    TARGET_SUCCESS_RATE,
    WHEEL_SPIN_THRESHOLD,
)
from .enums import (
    CEFRLevel,
    CFTiming,
    CFType,
    CueType,
    Dialect,
    Direction,
    Domain,
    EventType,
    Formality,
    FSRSState,
    ItemType,
    KCType,
    ProductionOnset,
    Rating,
    Skill,
)
from .audio import (
    Alignment,
    AnnotationDTO,
    AudioArtifact,
    AudioEncoding,
    ContrastOutcome,
    ProsodySummary,
    PronunciationResult,
    SpeechAnalysis,
    VADSegment,
    WordAlign,
)
from .events import Attempt, Event, EventLog
from .fsrs import (
    FSRS5_DEFAULT_WEIGHTS,
    FSRS_DECAY,
    FSRS_FACTOR,
    FSRSCard,
    FSRSParameters,
)
from .items import Cue, Item
from .kc import (
    BKTParams,
    Curriculum,
    KnowledgeComponent,
    PhonologyInfo,
    PrerequisiteGraph,
    QMatrix,
)
from .learner import (
    BKTState,
    CanDoStatus,
    EloState,
    FluencyMetrics,
    LearnerModelState,
    NeedsProfile,
    PlacementResult,
    RollingWindow,
)

__all__ = [
    # constants
    "MASTERY_THRESHOLD", "TARGET_SUCCESS_RATE", "SUCCESS_BAND_LOW", "SUCCESS_BAND_HIGH",
    "WHEEL_SPIN_THRESHOLD", "FSRS_REQUEST_RETENTION", "BKT_MAX_GUESS", "BKT_MAX_SLIP",
    "COVERAGE_MIN", "COVERAGE_MAX", "FSI_MILESTONES_HOURS", "DAVIES_ORAL_COVERAGE",
    "DIVERGENCE_SPEED_RISE", "DIVERGENCE_ACCURACY_DROP",
    # enums
    "KCType", "Skill", "Direction", "CueType", "ItemType", "CEFRLevel", "Dialect",
    "Formality", "Domain", "ProductionOnset", "CFType", "CFTiming", "FSRSState",
    "Rating", "EventType",
    # kc / curriculum
    "BKTParams", "PhonologyInfo", "KnowledgeComponent", "QMatrix", "PrerequisiteGraph",
    "Curriculum",
    # items
    "Cue", "Item",
    # fsrs
    "FSRSCard", "FSRSParameters", "FSRS5_DEFAULT_WEIGHTS", "FSRS_DECAY", "FSRS_FACTOR",
    # audio / speech layer
    "AudioEncoding", "AudioArtifact", "VADSegment", "WordAlign", "Alignment",
    "AnnotationDTO", "ProsodySummary", "ContrastOutcome", "PronunciationResult",
    "SpeechAnalysis",
    # events
    "Attempt", "Event", "EventLog",
    # learner
    "BKTState", "EloState", "FluencyMetrics", "NeedsProfile", "PlacementResult",
    "CanDoStatus", "RollingWindow", "LearnerModelState",
]
