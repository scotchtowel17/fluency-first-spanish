"""SL-3 verification: the REAL de Jong/Parselmouth extractor recovers known
syllable/pause structure from synthesized WAV fixtures, and rates are correct.
"""
from __future__ import annotations

import os
import tempfile

import pytest

from speech import fixtures as F
from speech import clauses, fluency


def _wav(gen):
    sig, sr, truth = gen(seed=1)
    p = os.path.join(tempfile.gettempdir(), f"slfix_{truth.label}.wav")
    F.write_wav(p, sig, sr)
    return p, truth


@pytest.mark.parametrize("gen", [F.single_run_fixture, F.fluent_fixture, F.disfluent_fixture])
def test_syllable_and_pause_counts_match_truth(gen):
    p, truth = _wav(gen)
    r = fluency.extract(p)
    assert r["syllable_count"] == truth.syllable_count, (r["syllable_count"], truth.syllable_count)
    assert r["silent_pauses"] == truth.silent_pauses
    assert r["runs"] == truth.runs


def test_articulation_rate_exceeds_speech_rate_when_paused():
    p, _ = _wav(F.disfluent_fixture)
    r = fluency.extract(p)
    # with internal pauses, articulation rate (per phonation time) > speech rate (per total)
    assert r["articulation_rate"] > r["speech_rate"]
    assert r["speech_rate"] > 0


def test_f0_contour_extracted():
    p, _ = _wav(F.fluent_fixture)
    r = fluency.extract(p)
    pros = r["prosody"]
    assert 100 < pros["f0_mean_hz"] < 160  # synthesized at 130 Hz
    assert len(pros["contour_f0_hz"]) > 0
    assert len(pros["stress_mark_times_s"]) == r["syllable_count"]


def test_pause_location_labels_mid_vs_end():
    # transcript with a clause boundary: pause before 'pero' should be END-clause
    words = [
        {"word": "está", "start": 0.3, "end": 0.6},
        {"word": "bien", "start": 0.7, "end": 1.0},
        {"word": "pero", "start": 1.8, "end": 2.1},   # clause-initial conjunction
        {"word": "caro", "start": 2.2, "end": 2.6},
    ]
    pauses = [(1.0, 1.8)]  # the gap before 'pero'
    out = clauses.label_pauses(pauses, words)
    assert out["end_clause_pauses"] == 1 and out["mid_clause_pauses"] == 0

    # a pause in the MIDDLE of a clause (before a content word) is mid-clause
    pauses2 = [(0.6, 0.7)]  # between 'está' and 'bien' (no clause boundary) -- too short anyway
    pauses3 = [(1.0, 1.4)]
    words3 = [
        {"word": "yo", "start": 0.3, "end": 0.5},
        {"word": "quiero", "start": 1.4, "end": 1.9},  # not clause-initial
    ]
    out3 = clauses.label_pauses(pauses3, words3)
    assert out3["mid_clause_pauses"] == 1 and out3["end_clause_pauses"] == 0


def test_filled_pause_and_repair_detection_from_transcript():
    assert clauses.count_filled_pauses("quiero este un café") >= 1
    assert clauses.count_filled_pauses("o sea, lo que digo") >= 1
    assert clauses.count_repairs("quiero quiero un café") == 1
    assert clauses.count_repairs("quiero un café") == 0
