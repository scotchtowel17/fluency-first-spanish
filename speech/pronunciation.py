"""Pronunciation assessment (SL-4) — intelligibility-calibrated, deterministic.

Scores a Spanish production for INTELLIGIBILITY, not nativeness (spec 4.2): an
intelligible, accented production scores HIGH. We never hard-gate on ASR; instead
low ASR/alignment confidence LOWERS the per-contrast confidence so the downstream
feedback gate suppresses an over-specific correction (anti-hallucination).

Three safety properties drive the design:

1. INTELLIGIBILITY NOT NATIVENESS. `utterance_score` blends prosody (not monotone,
   reasonable f0 range), completeness (words aligned vs. expected from the target
   text), and articulation-rate plausibility. None of these reward a native accent;
   they reward being understandable.

2. MULTI-DIALECT reference handling. A small variant table marks which phonological
   realizations are dialect variants (seseo/distinción, yeísmo, syllable-final /s/
   aspiration). For the learner's own dialect AND accepted cross-dialect variants the
   realization is ACCEPTED and NOT penalized: the ContrastOutcome carries
   `dialect_variant_accepted=True` and a high score. This is the key false-positive
   guard: a Peninsular `distinción` production scored for a LatAm learner (and the
   reverse) must not be flagged as an error.

3. FUNCTIONAL-LOAD weighting. Meaning-changing contrasts come first: /r/-/ɾ/
   (pero/perro), /p/-/b/ are 'high' functional load; seseo /s/-/θ/ is 'low' (it does
   not change meaning in any standard variety). Contrasts implicated by the transcript
   map to ContrastOutcome(kc_id, ...).

PHONEME-level scores stay OFF. Even with `enable_phoneme=True` (the feature flag) we
return `phoneme_scores=None` in this slice: the Stage-2 benchmark gate
(wav2vec2-xlsr-53-espeak-cv-ft -> GOP -> GOPT/E2E-R head) has not passed, and shipping
unvalidated phoneme scores would assert nativeness, violating 4.2. `score_phonemes_gop`
documents that path and returns None with a note.

This module is part of the GPL-isolated speech layer; it may import from
`app.contracts` (pure pydantic, no GPL) but is never imported by `app/`.

Determinism: no `datetime.now()` / `random`; all inputs are explicit. No GOP model or
oracle is invoked unless explicitly enabled AND configured, so tests are deterministic.
"""
from __future__ import annotations

import os
import unicodedata
from typing import Dict, List, Optional, Tuple, Union

from app.contracts import Alignment, ContrastOutcome, PronunciationResult

# --------------------------------------------------------------------------
# Plausible Spanish articulation-rate band (syllables/sec), used for the
# intelligibility "rate plausibility" term. A production far slower or faster
# than fluent Spanish is less intelligible; within the band is fully plausible.
# Conservative, wide band (we do not penalize accented-but-clear speech).
# --------------------------------------------------------------------------
ARTIC_RATE_MIN = 2.0   # very deliberate but still intelligible
ARTIC_RATE_MAX = 8.0   # fast native conversational ceiling
ARTIC_RATE_LOW_OK = 3.5
ARTIC_RATE_HIGH_OK = 7.0

# Prosody: an f0 range below this (semitones) reads as monotone/flat.
F0_RANGE_GOOD_ST = 4.0   # >= this is fully natural intonation
F0_RANGE_FLOOR_ST = 1.0  # <= this is essentially monotone

# Confidence gate: below this combined ASR/alignment confidence we treat the
# signal as unreliable and damp per-contrast confidence so downstream suppresses.
LOW_CONFIDENCE = 0.55


# --------------------------------------------------------------------------
# Multi-dialect variant table.
#
# Each phonological-contrast KC has, per dialect, the realization that variety
# uses. When the realization a learner produces matches EITHER their own dialect
# or another standard variety, it is an accepted variant (not an error). We do not
# have phoneme-level detection in this slice, so we operate at the level of "which
# realization does this dialect license" — the table is what makes cross-dialect
# productions score high rather than being flagged as false positives.
# --------------------------------------------------------------------------

# Dialects we recognize (mirrors app.contracts.enums.Dialect values).
_KNOWN_DIALECTS = {
    "latam_general", "mexican", "rioplatense", "caribbean", "peninsular",
}

# seseo vs distinción: /c/ before e,i and /z/ -> /s/ (seseo, all of LatAm) or /θ/
# (distinción, Peninsular). Meaning is never changed -> LOW functional load. Both
# realizations are standard and mutually accepted.
_SESEO_DISTINCION = {
    "latam_general": "seseo",
    "mexican": "seseo",
    "rioplatense": "seseo",
    "caribbean": "seseo",
    "peninsular": "distincion",
}

# yeísmo: ll/y -> /ʝ/ (yeísmo, most varieties) vs /ʎ/ (distinction, conservative
# Andean/Paraguayan) vs /ʃ~ʒ/ (rioplatense žeísmo). All accepted; LOW load.
_YEISMO = {
    "latam_general": "yeismo",
    "mexican": "yeismo",
    "rioplatense": "sheismo",
    "caribbean": "yeismo",
    "peninsular": "yeismo",
}

# syllable-final /s/ aspiration/elision: Caribbean (and much of Andalusia) aspirate
# coda /s/ -> [h]; highland varieties keep [s]. Accepted variant; LOW load.
_S_ASPIRATION = {
    "latam_general": "sibilant",
    "mexican": "sibilant",
    "rioplatense": "sibilant",
    "caribbean": "aspirated",
    "peninsular": "sibilant",
}

# Per-contrast variant tables keyed by the realization dimension.
_VARIANT_TABLES: Dict[str, Dict[str, str]] = {
    "phon.seseo_distincion": _SESEO_DISTINCION,
    "phon.yeismo": _YEISMO,
    "phon.s_aspiration": _S_ASPIRATION,
}

# Which contrasts are dialectal (variant accepted, never an error) vs. which are
# meaning-bearing learner targets. Functional load: 'high' = meaning-changing.
_FUNCTIONAL_LOAD: Dict[str, str] = {
    "phon.r_tap_trill": "high",     # pero/perro, caro/carro — meaning-changing
    "phon.p_b": "high",             # /p/-/b/ peso/beso, pata/bata
    "phon.b_v_merger": "high",      # b/v are ONE sound; contrasting them is the error
    "phon.pure_vowels": "high",     # vowel quality changes meaning (misa/mesa)
    "phon.seseo_distincion": "low", # casa/caza homophone in seseo — meaning unchanged
    "phon.yeismo": "low",           # haya/halla merged in yeísmo — meaning unchanged
    "phon.s_aspiration": "low",     # coda /s/ realization — meaning unchanged
}

# Contrasts that are purely dialectal realizations (always accepted for any standard
# variety) vs. learner production targets (errors are real, but still intelligibility
# scored, never nativeness).
_DIALECTAL_CONTRASTS = set(_VARIANT_TABLES.keys())


# --------------------------------------------------------------------------
# Transcript -> implicated contrasts.
#
# Map surface tokens to the phonological-contrast KCs they exercise. Deterministic,
# substring/word based. Minimal pairs (pero/perro) implicate the tap/trill KC; words
# with <c[ei]>/<z> implicate seseo/distinción; <ll>/<y> implicate yeísmo; coda <s>
# implicates aspiration; <p>/<b> minimal-ish pairs implicate /p/-/b/.
# --------------------------------------------------------------------------

# Explicit minimal-pair triggers for high-load production targets.
_TAP_TRILL_WORDS = {
    "pero", "perro", "caro", "carro", "coro", "corro", "pera", "perra",
    "para", "parra", "cero", "cerro", "ahora", "ahorra",
}
_P_B_WORDS = {
    "peso", "beso", "pata", "bata", "pala", "bala", "pesa", "besa",
    "punto", "bunto", "pino", "vino", "polo", "bolo",
}
_B_V_WORDS = {
    "baca", "vaca", "bello", "vello", "bario", "vario", "tubo", "tuvo",
    "bota", "vota", "basta", "vasta",
}


def _strip_accents(w: str) -> str:
    w = unicodedata.normalize("NFKD", (w or "").lower())
    return "".join(c for c in w if not unicodedata.combining(c))


def _norm(w: str) -> str:
    return _strip_accents(w).strip(".,;:!?¿¡()\"'")


def _tokens(transcript: str) -> List[str]:
    return [t for t in (_norm(w) for w in (transcript or "").split()) if t]


def implicated_contrasts(transcript: str) -> List[str]:
    """Return the phonological-contrast KC ids exercised by this transcript.

    Deterministic and order-stable. High-load production targets are detected by
    minimal-pair vocabulary; dialectal contrasts are detected by orthographic cues
    (<c[ei]>/<z>, <ll>/<y>, coda <s>) so that any normal sentence still exercises
    the dialect-acceptance path (the key false-positive guard).
    """
    toks = _tokens(transcript)
    found: List[str] = []

    def add(kc: str) -> None:
        if kc not in found:
            found.append(kc)

    for t in toks:
        if t in _TAP_TRILL_WORDS or "rr" in t:
            add("phon.r_tap_trill")
        if t in _P_B_WORDS:
            add("phon.p_b")
        if t in _B_V_WORDS:
            add("phon.b_v_merger")

    # Dialectal-realization cues over the whole (accent-stripped) transcript.
    joined = " ".join(toks)
    # seseo/distinción: 'ce','ci','z'
    if any(seq in joined for seq in ("ce", "ci", "z")):
        add("phon.seseo_distincion")
    # yeísmo: 'll' or a 'y' acting as a consonant (between/leading vowels)
    if "ll" in joined or any(t.startswith("y") or "ye" in t or "ya" in t or "yo" in t for t in toks):
        add("phon.yeismo")
    # syllable-final /s/: a token containing 's' followed by a consonant or word-final 's'
    if any(_has_coda_s(t) for t in toks):
        add("phon.s_aspiration")

    return found


_VOWELS = set("aeiou")


def _has_coda_s(tok: str) -> bool:
    if tok.endswith("s"):
        return True
    for i, ch in enumerate(tok[:-1]):
        if ch == "s" and tok[i + 1] not in _VOWELS:
            return True
    return False


# --------------------------------------------------------------------------
# Dialect acceptance.
# --------------------------------------------------------------------------
def _variant_accepted(kc_id: str, learner_dialect: str) -> bool:
    """Is the realization of `kc_id` an accepted variant for `learner_dialect`?

    Purely-dialectal contrasts (seseo/distinción, yeísmo, /s/-aspiration) are ALWAYS
    accepted: every standard variety's realization is licensed, so scoring a Peninsular
    production for a LatAm learner (and vice versa) is never an error. Non-dialectal,
    meaning-bearing contrasts (/r/-/ɾ/, /p/-/b/) are not "accepted variants" — they are
    production targets — but they are still scored for intelligibility, never nativeness.
    """
    return kc_id in _DIALECTAL_CONTRASTS


# --------------------------------------------------------------------------
# Alignment / completeness helpers.
# --------------------------------------------------------------------------
def _alignment_words(alignment: Union[Dict, Alignment, None]) -> Tuple[List[Dict], float]:
    """Normalize alignment (dict or Alignment) to (words, overall_confidence)."""
    if alignment is None:
        return [], 1.0
    if isinstance(alignment, Alignment):
        words = [
            {"word": w.word, "start": w.start_s, "end": w.end_s, "confidence": w.confidence}
            for w in alignment.words
        ]
        return words, float(alignment.overall_confidence)
    # dict form: {'words': [{word,start_s/start,end_s/end,confidence}], 'overall_confidence'}
    raw = alignment.get("words", []) or []
    words = []
    for w in raw:
        words.append({
            "word": w.get("word", ""),
            "start": w.get("start_s", w.get("start", 0.0)),
            "end": w.get("end_s", w.get("end", 0.0)),
            "confidence": w.get("confidence", 1.0),
        })
    conf = float(alignment.get("overall_confidence", 1.0))
    return words, conf


def _completeness(words: List[Dict], target_text: Optional[str], transcript: str) -> float:
    """Fraction of expected words that were aligned. Reference is the target text if
    available, else the transcript itself (in which case any aligned word counts)."""
    aligned_n = len(words)
    expected = _tokens(target_text) if target_text else _tokens(transcript)
    n_expected = len(expected)
    if n_expected == 0:
        # No reference: completeness is neutral-high if anything aligned at all.
        return 1.0 if aligned_n > 0 else 0.5
    return _clamp(aligned_n / n_expected, 0.0, 1.0)


# --------------------------------------------------------------------------
# Scoring primitives.
# --------------------------------------------------------------------------
def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _rate_plausibility(artic_rate: float) -> float:
    """1.0 inside the comfortable band, tapering to ~0 outside the wide bounds.
    Accented-but-clear speech sits comfortably inside; only implausibly slow/fast
    (often a measurement or intelligibility problem) is penalized."""
    r = artic_rate
    if r <= 0:
        return 0.0
    if ARTIC_RATE_LOW_OK <= r <= ARTIC_RATE_HIGH_OK:
        return 1.0
    if r < ARTIC_RATE_LOW_OK:
        if r <= ARTIC_RATE_MIN:
            return _clamp((r - 1.0) / (ARTIC_RATE_MIN - 1.0)) * 0.5
        return 0.5 + 0.5 * (r - ARTIC_RATE_MIN) / (ARTIC_RATE_LOW_OK - ARTIC_RATE_MIN)
    # r > ARTIC_RATE_HIGH_OK
    if r >= ARTIC_RATE_MAX:
        return 0.4
    return 1.0 - 0.6 * (r - ARTIC_RATE_HIGH_OK) / (ARTIC_RATE_MAX - ARTIC_RATE_HIGH_OK)


def prosody_score(prosody: Dict) -> float:
    """Prosody intelligibility from f0 range + monotone flag. A natural pitch range
    scores high; a flat/monotone contour scores lower (but never zero — monotone is a
    minor intelligibility issue, not an unintelligibility)."""
    rng = float(prosody.get("f0_range_semitones", 0.0) or 0.0)
    is_monotone = bool(prosody.get("is_monotone", False))
    if rng >= F0_RANGE_GOOD_ST:
        base = 1.0
    elif rng <= F0_RANGE_FLOOR_ST:
        base = 0.5
    else:
        base = 0.5 + 0.5 * (rng - F0_RANGE_FLOOR_ST) / (F0_RANGE_GOOD_ST - F0_RANGE_FLOOR_ST)
    if is_monotone:
        base = min(base, 0.6)
    return round(_clamp(base), 4)


def _contrast_score(kc_id: str, accepted: bool) -> float:
    """Per-contrast intelligibility score. For accepted dialect variants we return a
    HIGH score (the realization is correct for some standard variety). For production
    targets we return a high-but-not-perfect default (we have no phoneme detector in
    this slice, so we do not assert an error — intelligibility-first, conservative)."""
    if accepted:
        return 0.95
    # Non-dialectal production target: conservative high default. We never fabricate a
    # low score without phoneme-level evidence (which is gated off, Stage 2).
    return 0.85


# --------------------------------------------------------------------------
# Public API.
# --------------------------------------------------------------------------
def score(
    wav_path: str,
    transcript: str,
    alignment: Union[Dict, Alignment, None],
    fluency_features: Dict,
    dialect: str = "latam_general",
    enable_phoneme: bool = False,
) -> PronunciationResult:
    """Intelligibility-calibrated pronunciation assessment.

    Parameters
    ----------
    wav_path : str
        Path to the recording. Present for the Stage-2 GOP path / oracle calibration;
        this slice scores deterministically from `fluency_features` + alignment and does
        not re-extract (keeps tests deterministic and avoids double GPL extraction).
    transcript : str
        ASR transcript of the production (drives implicated-contrast mapping).
    alignment : dict | Alignment | None
        Forced alignment (word timings + confidence). Used for completeness and the
        confidence gate. Never hard-gates.
    fluency_features : dict
        Output of `speech.fluency.extract` (must contain 'articulation_rate' and a
        'prosody' sub-dict).
    dialect : str
        Learner's primary dialect (mirrors app.contracts.enums.Dialect values). Used
        for multi-dialect variant acceptance.
    enable_phoneme : bool
        Feature flag for phoneme-level GOP scores. Even when True, phoneme_scores stays
        None in this slice (Stage-2 benchmark gate not passed).

    Returns
    -------
    PronunciationResult (deterministic).
    """
    prosody = (fluency_features or {}).get("prosody", {}) or {}
    artic_rate = float((fluency_features or {}).get("articulation_rate", 0.0) or 0.0)

    words, align_conf = _alignment_words(alignment)
    target_text = None  # target text, if scripted, is folded into completeness below
    # If the caller threaded a target via fluency_features, honor it (optional).
    target_text = (fluency_features or {}).get("target_text", None)

    # --- combined reliability for the confidence gate (never a hard gate) ---
    asr_conf = float((fluency_features or {}).get("asr_confidence", align_conf))
    combined_conf = _clamp(min(asr_conf, align_conf))
    low_conf = combined_conf < LOW_CONFIDENCE

    # --- utterance-level intelligibility blend ---
    pscore = prosody_score(prosody)
    completeness = _completeness(words, target_text, transcript)
    rate_plaus = _rate_plausibility(artic_rate)
    # Weights: completeness (you said the words) and rate plausibility dominate
    # intelligibility; prosody is suprasegmental and weighted lower. Sum = 1.0.
    utterance = 0.45 * completeness + 0.30 * rate_plaus + 0.25 * pscore
    utterance_score = round(_clamp(utterance), 4)

    # --- per-word scores (intelligibility proxy from alignment confidence) ---
    word_scores = [round(_clamp(float(w.get("confidence", 1.0))), 4) for w in words]

    # --- per-contrast outcomes ---
    contrast_outcomes: List[ContrastOutcome] = []
    for kc_id in implicated_contrasts(transcript):
        accepted = _variant_accepted(kc_id, dialect)
        load = _FUNCTIONAL_LOAD.get(kc_id, "high")
        cscore = _contrast_score(kc_id, accepted)
        # Confidence-gated: damp the outcome confidence when the signal is unreliable
        # so the downstream gate suppresses an over-specific correction.
        c_conf = combined_conf if low_conf else round(_clamp(0.7 + 0.3 * combined_conf), 4)
        contrast_outcomes.append(
            ContrastOutcome(
                kc_id=kc_id,
                score=round(cscore, 4),
                functional_load=load,
                confidence=round(_clamp(c_conf), 4),
                dialect_variant_accepted=accepted,
            )
        )

    # --- phoneme scores: gated OFF (Stage-2 benchmark not passed) ---
    phoneme_scores: Optional[List[float]] = None
    if enable_phoneme:
        # Even with the flag on, we do not ship phoneme scores in this slice.
        phoneme_scores = score_phonemes_gop(wav_path, transcript, alignment, dialect)

    # --- commercial oracle (calibration only, gated) ---
    oracle = OracleAdapter()
    oracle_used = False  # not invoked in the scoring path; calibration is offline

    return PronunciationResult(
        utterance_score=utterance_score,
        word_scores=word_scores,
        contrast_outcomes=contrast_outcomes,
        prosody_score=pscore,
        phoneme_scores=phoneme_scores,
        oracle_used=oracle_used,
    )


# --------------------------------------------------------------------------
# Stage-2 phoneme GOP scaffold (NOT shipped).
# --------------------------------------------------------------------------
def score_phonemes_gop(
    wav_path: str,
    transcript: str,
    alignment: Union[Dict, Alignment, None] = None,
    dialect: str = "latam_general",
) -> Optional[List[float]]:
    """Documented Stage-2 phoneme Goodness-Of-Pronunciation path. Returns None.

    Intended pipeline (NOT shipped until the Stage-2 human-rater benchmark gate passes):

        1. Acoustic model: `wav2vec2-xlsr-53-espeak-cv-ft` produces phone-level posterior
           probabilities over an eSpeak phone inventory (multilingual, CC-licensed).
        2. GOP: from the forced alignment + posteriors compute per-phone Goodness-Of-
           Pronunciation (log-posterior-ratio GOP, Witt & Young).
        3. Head: feed GOP features to a GOPT (GOP-Transformer) or E2E-R regression head
           calibrated against human intelligibility ratings on real L2-Spanish audio.

    Why None now: no open Spanish phoneme benchmark exists (see speech.fixtures), so
    absolute phoneme scores are unvalidated. Shipping them would assert NATIVENESS and
    risk false-positive corrections — both prohibited (spec 4.2). The feature flag exists
    so the wiring can be exercised, but the gate keeps user-facing phoneme scores OFF.
    """
    _ = (wav_path, transcript, alignment, dialect)  # reserved for the Stage-2 path
    return None


# --------------------------------------------------------------------------
# Commercial oracle adapter (calibration only, key-gated).
# --------------------------------------------------------------------------
class OracleAdapter:
    """Adapter for a commercial pronunciation oracle (Azure Speech / SpeechAce), used
    ONLY for offline calibration of our intelligibility scores — never on the user-facing
    path. It is unavailable unless a vendor API key is present in the environment.

    `is_available` is False without a key; calling `score` without a key raises clearly.
    `oracle_used` on a PronunciationResult reflects whether the oracle actually ran (it
    does not in the deterministic scoring path).
    """

    def __init__(self, env: Optional[Dict[str, str]] = None) -> None:
        env = env if env is not None else dict(os.environ)
        self.azure_key = env.get("AZURE_SPEECH_KEY")
        self.speechace_key = env.get("SPEECHACE_KEY")
        if self.azure_key:
            self.provider = "azure"
        elif self.speechace_key:
            self.provider = "speechace"
        else:
            self.provider = None

    @property
    def is_available(self) -> bool:
        return self.provider is not None

    def score(self, wav_path: str, transcript: str, dialect: str = "latam_general") -> Dict:
        """Call the commercial oracle. Raises if no key is configured.

        This is intentionally a stub: even with a key we do not make network calls in
        this slice. The method exists so the calibration harness can detect availability
        and so the no-key error path is testable.
        """
        if not self.is_available:
            raise RuntimeError(
                "OracleAdapter.score called without a vendor API key. Set AZURE_SPEECH_KEY "
                "or SPEECHACE_KEY. The oracle is for offline calibration only and is never "
                "invoked on the user-facing scoring path."
            )
        raise NotImplementedError(
            f"OracleAdapter[{self.provider}] network calibration is not enabled in this slice."
        )
