"""THE GUARD (methodology 7.3) — no unvalidated LLM content reaches a learner.

This module is the load-bearing, heavily-tested component of WS-C. The LLM is an
untrusted provider; everything it produces passes through `validate_text` (for
graded input) or `validate_and_promote_item` (for exercises) before it can be
served. Difficulty is NEVER read from an LLM rating — the measurement model sets
`elo_difficulty` (adaptive-layer D/E).

Validation rules for a candidate text, given `known_lemmas` and `max_rank`:
  allowed = allowlist_for_max_rank(max_rank) ∪ known_lemmas
  1. coverage(text, allowed) >= COVERAGE_MIN (0.95)
  2. no token whose lemma rank > max_rank (OUT OF BAND) — hard reject
  3. only Spanish letters; reject other scripts / obvious hallucination markers
  4. (advisory) coverage <= COVERAGE_MAX flagged as "too easy"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Set, Tuple

from app.contracts import (
    COVERAGE_MAX,
    COVERAGE_MIN,
    Event,
    EventLog,
    EventType,
    Item,
)
from app.data.frequency_es import (
    RANK,
    allowlist_for_max_rank,
    lemmatize,
    text_coverage,
    tokenize,
)

# Characters legal in Spanish surface text (letters, accents, punctuation, digits).
# Anything outside this set (other scripts, emoji, markup) is treated as a strong
# non-Spanish / hallucination signal.
_SPANISH_CHARS_RE = re.compile(
    r"^[a-záéíóúñüA-ZÁÉÍÓÚÑÜ0-9\s.,;:¡!¿?'\"()\-–—%€$ºª…]*$"
)

# Obvious hallucination / meta markers that should never appear in graded input.
_HALLUCINATION_MARKERS: Tuple[str, ...] = (
    "as an ai",
    "language model",
    "lorem ipsum",
    "[redacted]",
    "<unknown>",
    "i cannot",
    "i'm sorry",
    "i am sorry",
)


@dataclass
class ValidationResult:
    """Outcome of guarding one candidate."""

    ok: bool
    coverage: float
    out_of_band: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


def _has_non_spanish_chars(text: str) -> bool:
    return _SPANISH_CHARS_RE.match(text) is None


def _hallucination_markers_in(text: str) -> List[str]:
    low = text.lower()
    return [m for m in _HALLUCINATION_MARKERS if m in low]


def _out_of_band_tokens(text: str, allowed: Set[str], max_rank: int) -> List[str]:
    """Tokens that are NOT within the frequency allowlist for this band (7.3).

    Flags both (a) in-corpus lemmas ranked beyond `max_rank` AND (b) off-corpus
    tokens (rank None) that are neither allowlisted nor in the learner's known set.
    Treating off-corpus tokens as out-of-band closes the bypass where a short
    hallucinated non-word kept coverage above threshold yet was served anyway.
    """
    oob: List[str] = []
    for tok in tokenize(text):
        lemma = lemmatize(tok)
        if lemma in allowed:
            continue
        rank = RANK.get(lemma)
        if rank is None or rank > max_rank:
            oob.append(tok)
    return oob


def validate_text(
    text: str, known_lemmas: Set[str], max_rank: int
) -> ValidationResult:
    """Guard a candidate graded-input text. See module docstring for the rules."""
    reasons: List[str] = []
    allowed: Set[str] = set(allowlist_for_max_rank(max_rank)) | set(known_lemmas or set())

    coverage, coverage_oob = text_coverage(text, allowed)

    # Rule 3: script / hallucination markers.
    non_spanish = _has_non_spanish_chars(text)
    if non_spanish:
        reasons.append("non_spanish_characters")
    markers = _hallucination_markers_in(text)
    if markers:
        reasons.append("hallucination_markers:" + ",".join(markers))

    # Rule 2: frequency-allowlist ceiling (in-corpus-too-rare AND off-corpus).
    rank_oob = _out_of_band_tokens(text, allowed, max_rank)
    if rank_oob:
        reasons.append("out_of_band_rank")

    # Rule 1: coverage floor.
    if coverage < COVERAGE_MIN:
        reasons.append(f"coverage_below_min:{coverage:.4f}<{COVERAGE_MIN}")

    # Rule 4 (advisory): too easy.
    if coverage > COVERAGE_MAX:
        reasons.append(f"coverage_above_max_advisory:{coverage:.4f}>{COVERAGE_MAX}")

    # Empty text is never servable as graded input.
    if not tokenize(text):
        reasons.append("empty_text")

    # The full out-of-band report: rank-OOB plus any not-known tokens, deduped,
    # order-stable (rank-oob first, then coverage tokens).
    out_of_band: List[str] = list(rank_oob)
    for t in coverage_oob:
        if t not in out_of_band:
            out_of_band.append(t)

    # ok requires: coverage floor met, no rank-OOB, Spanish-only, no markers,
    # non-empty. The "too easy" advisory does NOT block.
    hard_fail = (
        coverage < COVERAGE_MIN
        or bool(rank_oob)
        or non_spanish
        or bool(markers)
        or not tokenize(text)
    )
    return ValidationResult(
        ok=not hard_fail,
        coverage=coverage,
        out_of_band=out_of_band,
        reasons=reasons,
    )


def _item_text_fields(item: Item) -> List[str]:
    """The GENERATED Spanish content fields the guard must coverage-check.

    Deliberately excludes the fixed instructional `prompt` (template scaffolding,
    not LLM-produced graded content) and L1/image/audio cues (not Spanish running
    text). The safety concern is the Spanish the learner must read/produce: cue
    context sentences / L2 definitions, the expected target forms, and target_form.
    """
    fields: List[str] = []
    if item.cue is not None and item.cue.content and not item.cue.is_l1:
        # Only L2 running-text cues are coverage-checked; IMAGE/AUDIO refs are not.
        if item.cue.cue_type.value in {"context_sentence", "l2_definition"}:
            fields.append(item.cue.content)
    for e in item.expected:
        if e:
            fields.append(e)
    if item.target_form:
        fields.append(item.target_form)
    return fields


def validate_and_promote_item(
    item: Item, known_lemmas: Set[str], max_rank: int
) -> Optional[Item]:
    """Validate an item's Spanish text fields. On pass, return a copy with
    `source='llm_validated'` (servable). On fail, return None. NEVER promote
    out-of-band content."""
    texts = _item_text_fields(item)
    combined = " ".join(texts).strip()
    if not combined:
        # Nothing to validate is not the same as "safe": refuse to promote.
        return None
    result = validate_text(combined, known_lemmas, max_rank)
    if not result.ok:
        return None
    return item.model_copy(update={"source": "llm_validated"})


def generate_validated_text(
    generator,
    known_lemmas: Set[str],
    max_rank: int,
    topic: str,
    n_sentences: int,
    max_attempts: int = 3,
    event_log: Optional[EventLog] = None,
    learner_id: str = "unknown",
    now: Optional[datetime] = None,
) -> Tuple[Optional[str], ValidationResult]:
    """Regeneration loop: generate -> validate; on out-of-band failure, regenerate
    with tightened constraints. After `max_attempts` failures, return (None, result)
    and append a CONTENT_REJECTED Event (the content is never served).

    Deterministic: no clock is read internally. `now` (the rejection-event
    timestamp) must be supplied by the caller; if omitted we fall back to the
    earliest representable time rather than the wall clock.
    """
    last_result = ValidationResult(ok=False, coverage=0.0, reasons=["no_attempt"])
    # Start at the requested band and tighten (lower the ceiling) each retry so a
    # provider that drifts out of band is pushed back toward high-frequency lemmas.
    current_max_rank = max_rank
    for attempt in range(max_attempts):
        candidate = generator.generate_graded_text(
            known_lemmas=known_lemmas,
            max_rank=current_max_rank,
            topic=topic,
            n_sentences=n_sentences,
        )
        last_result = validate_text(candidate, known_lemmas, max_rank)
        if last_result.ok:
            return candidate, last_result
        # Tighten: drop the ceiling toward the most frequent lemmas for the retry.
        current_max_rank = max(1, current_max_rank // 2)

    if event_log is not None:
        ts = now if now is not None else datetime.min
        event_log.append(
            Event(
                type=EventType.CONTENT_REJECTED,
                learner_id=learner_id,
                timestamp=ts,
                payload={
                    "topic": topic,
                    "max_rank": max_rank,
                    "n_sentences": n_sentences,
                    "attempts": max_attempts,
                    "coverage": last_result.coverage,
                    "out_of_band": last_result.out_of_band,
                    "reasons": last_result.reasons,
                },
            )
        )
    return None, last_result
