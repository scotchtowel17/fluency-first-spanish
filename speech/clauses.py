"""Pause-location labelling: mid- vs end-clause (methodology 0.1).

Mid-clause silent pauses index ongoing L2 encoding difficulty and predict
proficiency more strongly than end-clause pauses (Suzuki & Kormos), so locating
each pause relative to clause boundaries is the highest-value, app-specific
computation. The spec recommends spaCy-es; spaCy will not build on this Python/
platform, so we use a deterministic rule-based Spanish clause segmenter
(coordinating/subordinating conjunctions + sentence boundaries). spaCy-es is a
drop-in upgrade behind the same interface.
"""
from __future__ import annotations

import unicodedata
from typing import Dict, List, Tuple

# Tokens that typically START a new clause in Spanish (coordinators + subordinators
# + relatives). A silent pause adjacent to one of these is an END-clause pause.
_CLAUSE_INITIAL = {
    "y", "e", "o", "u", "pero", "sino", "porque", "pues", "que", "quien", "quienes",
    "cuando", "donde", "como", "si", "aunque", "mientras", "entonces", "así", "luego",
    "después", "ni", "aunque", "por", "para",  # 'por que'/'para que' onsets
}


def _norm(w: str) -> str:
    w = unicodedata.normalize("NFKD", (w or "").lower())
    return "".join(c for c in w if not unicodedata.combining(c)).strip(".,;:!?¿¡")


def label_pauses(
    pause_intervals: List[Tuple[float, float]],
    words: List[Dict],
) -> Dict:
    """Classify each silent pause as mid- or end-clause.

    `words` are alignment dicts with 'word', 'start', 'end'. A pause between two
    words is END-clause if the FOLLOWING word is clause-initial or the pause is
    utterance-final/initial; otherwise MID-clause (the dysfluency-relevant kind).
    Ambiguous pauses default to MID-clause (the conservative, proficiency-relevant
    direction).
    """
    if not words:
        # no transcript: treat all internal pauses as mid-clause (conservative)
        return {"mid_clause_pauses": len(pause_intervals), "end_clause_pauses": 0,
                "labels": ["mid"] * len(pause_intervals)}

    starts = [w["start"] for w in words]
    ends = [w["end"] for w in words]
    labels: List[str] = []
    mid = end = 0
    last_word_end = ends[-1] if ends else 0.0
    first_word_start = starts[0] if starts else 0.0

    for (ps, pe) in pause_intervals:
        # utterance-final or -initial pause => end-clause (boundary silence)
        if pe <= first_word_start + 1e-3 or ps >= last_word_end - 1e-3:
            labels.append("end"); end += 1; continue
        # find the word that ends just before this pause, and the word after it
        after_idx = None
        for i, st in enumerate(starts):
            if st >= pe - 1e-3:
                after_idx = i
                break
        following = _norm(words[after_idx]["word"]) if after_idx is not None else ""
        if following in _CLAUSE_INITIAL:
            labels.append("end"); end += 1
        else:
            labels.append("mid"); mid += 1
    return {"mid_clause_pauses": mid, "end_clause_pauses": end, "labels": labels}


# Spanish filled-pause / filler markers (4.9) — detected from the transcript.
_FILLERS = {"este", "pues", "eh", "em", "mmm", "o", "sea", "bueno", "esto"}
_FILLER_PHRASES = ["o sea", "es que"]


def count_filled_pauses(transcript: str) -> int:
    t = " " + " ".join(_norm(w) for w in transcript.split()) + " "
    n = sum(t.count(f" {f} ") for f in ("este", "eh", "em", "mmm", "esto"))
    n += sum(t.count(p) for p in _FILLER_PHRASES)
    return n


def count_repairs(transcript: str) -> int:
    """False starts / immediate repetitions (token n-gram repeats) from transcript."""
    toks = [_norm(w) for w in transcript.split() if _norm(w)]
    repeats = sum(1 for i in range(1, len(toks)) if toks[i] == toks[i - 1])
    return repeats
