"""Comprehension checks (methodology 7.7) — input-mastery is comprehension, not
play-time.

`build_comprehension_check(passage)` makes a COMPREHENSION_CHECK item whose
`expected` answers are the salient content lemmas of the passage (gist/detail).
`score_comprehension(expected, answer)` is a deterministic keyword/overlap match
in [0,1] — the engine should use THIS result as input-mastery, never minutes spent.
"""
from __future__ import annotations

from typing import List

from app.contracts import Cue, CueType, Direction, Item, ItemType, Skill
from app.data.frequency_es import lemmatize, tokenize

# Function-word lemmas carry little comprehension signal; exclude from keywords.
_STOPWORD_LEMMAS = {
    "el", "de", "que", "y", "a", "en", "un", "se", "no", "por", "con", "su",
    "para", "como", "le", "lo", "todo", "pero", "o", "este", "otro", "ese",
    "si", "me", "ya", "muy", "sin", "mi", "mismo", "yo", "también", "ni",
    "nos", "tan", "qué", "eso", "sobre", "hasta", "entre", "así", "desde",
    "cada", "nada", "tanto",
}


def _content_lemmas(text: str) -> List[str]:
    """Salient (content-bearing) lemmas in order of first appearance, deduped."""
    seen = set()
    out: List[str] = []
    for tok in tokenize(text):
        lemma = lemmatize(tok)
        if lemma in _STOPWORD_LEMMAS:
            continue
        if lemma in seen:
            continue
        seen.add(lemma)
        out.append(lemma)
    return out


def build_comprehension_check(
    passage: str,
    item_id: str = "item.comprehension_check",
    max_keywords: int = 8,
) -> Item:
    """Build a COMPREHENSION_CHECK item for `passage`.

    The expected answers are the passage's salient content lemmas (gist/detail).
    Direction is RECEPTIVE (comprehension is the point — allowed by the Item schema).
    """
    keywords = _content_lemmas(passage)[:max_keywords]
    return Item(
        id=item_id,
        item_type=ItemType.COMPREHENSION_CHECK,
        kc_ids=["meta.comprehension"],
        skill=Skill.LISTENING,
        direction=Direction.RECEPTIVE,
        prompt="¿De qué trata el texto? Escribe las ideas principales.",
        cue=Cue(cue_type=CueType.CONTEXT_SENTENCE, content=passage, is_l1=False),
        expected=keywords,
        source="curated",  # the check itself is a deterministic template, not LLM text
    )


def score_comprehension(expected: List[str], answer: str) -> float:
    """Deterministic keyword-overlap score in [0,1] (7.7).

    Fraction of `expected` keyword lemmas the learner's `answer` mentions. Matching
    is lemma-based so inflected forms count. Empty expected -> 1.0 (nothing to miss);
    empty answer -> 0.0.
    """
    if not expected:
        return 1.0
    answer_lemmas = {lemmatize(tok) for tok in tokenize(answer)}
    if not answer_lemmas:
        return 0.0
    expected_lemmas = [lemmatize(e) for e in expected]
    hits = sum(1 for e in expected_lemmas if e in answer_lemmas)
    return hits / len(expected_lemmas)
