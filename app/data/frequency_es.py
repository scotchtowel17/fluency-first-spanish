"""Spanish frequency corpus + lexical-coverage model (methodology 2.4 / 7.3).

The list below is a frequency-ordered set of high-frequency Spanish lemmas in
approximately the Mark Davies ordering. Per the methodology's epistemic note,
these ranks are fixture-grade, not filing-grade: ordering is broadly correct and
the coverage curve is anchored to the published Davies oral-coverage points
(DAVIES_ORAL_COVERAGE), but exact per-lemma ranks should be re-sourced before
being treated as load-bearing.

This module is the canonical corpus utility: the content validator (WS-C) builds
its frequency allowlist and post-generation coverage check on top of these
functions; the dashboard (WS-E) renders "you understand ~X% of speech" from
`coverage_for_known_lemmas`.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Set, Tuple

from app.contracts.constants import DAVIES_ORAL_COVERAGE

# (lemma, pos, english gloss, is_concrete) in approximate frequency order.
# Concreteness drives image-preferred meaning cues (2.10).
_FREQ: List[Tuple[str, str, str, bool]] = [
    ("el", "art", "the", False), ("de", "prep", "of", False), ("que", "conj", "that", False),
    ("y", "conj", "and", False), ("a", "prep", "to", False), ("en", "prep", "in", False),
    ("un", "art", "a/one", False), ("ser", "verb", "to be (essential)", False),
    ("se", "pron", "oneself", False), ("no", "adv", "no/not", False), ("haber", "verb", "to have (aux)", False),
    ("por", "prep", "for/by", False), ("con", "prep", "with", False), ("su", "det", "his/her", False),
    ("para", "prep", "for/to", False), ("como", "conj", "like/as", False), ("estar", "verb", "to be (state)", False),
    ("tener", "verb", "to have", False), ("le", "pron", "to him/her", False), ("lo", "pron", "it/him", False),
    ("todo", "det", "all/everything", False), ("pero", "conj", "but", False), ("hacer", "verb", "to do/make", False),
    ("o", "conj", "or", False), ("poder", "verb", "to be able", False), ("decir", "verb", "to say", False),
    ("este", "det", "this", False), ("ir", "verb", "to go", False), ("otro", "det", "other", False),
    ("ese", "det", "that", False), ("si", "conj", "if", False), ("me", "pron", "me", False),
    ("ya", "adv", "already", False), ("ver", "verb", "to see", False), ("porque", "conj", "because", False),
    ("dar", "verb", "to give", False), ("cuando", "conj", "when", False), ("muy", "adv", "very", False),
    ("sin", "prep", "without", False), ("vez", "noun", "time/occasion", False), ("mucho", "det", "much/a lot", False),
    ("saber", "verb", "to know", False), ("qué", "pron", "what", False), ("sobre", "prep", "on/about", False),
    ("mi", "det", "my", False), ("alguno", "det", "some", False), ("mismo", "adj", "same", False),
    ("yo", "pron", "I", False), ("también", "adv", "also", False), ("hasta", "prep", "until", False),
    ("año", "noun", "year", False), ("dos", "num", "two", False), ("querer", "verb", "to want/love", False),
    ("entre", "prep", "between", False), ("así", "adv", "thus/so", False), ("primero", "adj", "first", False),
    ("desde", "prep", "from/since", False), ("grande", "adj", "big", True), ("eso", "pron", "that", False),
    ("ni", "conj", "neither/nor", False), ("nos", "pron", "us", False), ("llegar", "verb", "to arrive", False),
    ("pasar", "verb", "to pass/happen", False), ("tiempo", "noun", "time/weather", False), ("ella", "pron", "she", False),
    ("día", "noun", "day", False), ("uno", "num", "one", False), ("bien", "adv", "well", False),
    ("poco", "det", "little/few", False), ("deber", "verb", "must/owe", False), ("entonces", "adv", "then", False),
    ("poner", "verb", "to put", False), ("cosa", "noun", "thing", True), ("tanto", "det", "so much", False),
    ("hombre", "noun", "man", True), ("parecer", "verb", "to seem", False), ("nuestro", "det", "our", False),
    ("tan", "adv", "so", False), ("donde", "adv", "where", False), ("ahora", "adv", "now", False),
    ("parte", "noun", "part", False), ("después", "adv", "after", False), ("vida", "noun", "life", False),
    ("quedar", "verb", "to stay/remain", False), ("siempre", "adv", "always", False), ("creer", "verb", "to believe", False),
    ("hablar", "verb", "to speak", False), ("llevar", "verb", "to carry/take", False), ("dejar", "verb", "to leave/let", False),
    ("nada", "pron", "nothing", False), ("cada", "det", "each", False), ("seguir", "verb", "to follow/continue", False),
    ("menos", "adv", "less", False), ("nuevo", "adj", "new", False), ("encontrar", "verb", "to find", False),
    ("casa", "noun", "house", True), ("mujer", "noun", "woman", True), ("niño", "noun", "child", True),
    ("gustar", "verb", "to please/like", False), ("agua", "noun", "water", True), ("comer", "verb", "to eat", False),
    ("trabajar", "verb", "to work", False), ("vivir", "verb", "to live", False), ("escribir", "verb", "to write", False),
    ("leer", "verb", "to read", False), ("comprar", "verb", "to buy", False), ("entender", "verb", "to understand", False),
    ("venir", "verb", "to come", False), ("pensar", "verb", "to think", False), ("salir", "verb", "to leave/go out", False),
    ("volver", "verb", "to return", False), ("conocer", "verb", "to know (be familiar)", False),
    ("sentir", "verb", "to feel", False), ("contar", "verb", "to count/tell", False), ("empezar", "verb", "to begin", False),
    ("buscar", "verb", "to look for", False), ("esperar", "verb", "to wait/hope", False), ("ayudar", "verb", "to help", False),
    ("necesitar", "verb", "to need", False), ("usar", "verb", "to use", False), ("preguntar", "verb", "to ask", False),
    ("comida", "noun", "food", True), ("ciudad", "noun", "city", True), ("país", "noun", "country", True),
    ("calle", "noun", "street", True), ("coche", "noun", "car", True), ("trabajo", "noun", "work/job", False),
    ("escuela", "noun", "school", True), ("libro", "noun", "book", True), ("mano", "noun", "hand", True),
    ("ojo", "noun", "eye", True), ("cabeza", "noun", "head", True), ("amigo", "noun", "friend", True),
    ("padre", "noun", "father", True), ("madre", "noun", "mother", True), ("hijo", "noun", "son", True),
    ("nombre", "noun", "name", False), ("momento", "noun", "moment", False), ("manera", "noun", "way/manner", False),
    ("problema", "noun", "problem", False), ("dinero", "noun", "money", True), ("noche", "noun", "night", False),
    ("mañana", "noun", "morning/tomorrow", False), ("hora", "noun", "hour", False), ("semana", "noun", "week", False),
    ("mes", "noun", "month", False), ("mundo", "noun", "world", True), ("lugar", "noun", "place", True),
    ("forma", "noun", "form/shape", False), ("caso", "noun", "case", False), ("punto", "noun", "point", False),
    ("gente", "noun", "people", True), ("grupo", "noun", "group", True), ("número", "noun", "number", False),
    ("bueno", "adj", "good", False), ("malo", "adj", "bad", False), ("pequeño", "adj", "small", True),
    ("alto", "adj", "tall/high", True), ("bajo", "adj", "low/short", True), ("largo", "adj", "long", True),
    ("joven", "adj", "young", True), ("viejo", "adj", "old", True), ("bonito", "adj", "pretty", True),
    ("feliz", "adj", "happy", False), ("difícil", "adj", "difficult", False), ("fácil", "adj", "easy", False),
    ("importante", "adj", "important", False), ("posible", "adj", "possible", False), ("último", "adj", "last", False),
    ("mejor", "adj", "better/best", False), ("peor", "adj", "worse/worst", False), ("cierto", "adj", "certain", False),
    ("rojo", "adj", "red", True), ("blanco", "adj", "white", True), ("negro", "adj", "black", True),
    ("verde", "adj", "green", True), ("azul", "adj", "blue", True), ("perro", "noun", "dog", True),
    ("gato", "noun", "cat", True), ("mesa", "noun", "table", True), ("silla", "noun", "chair", True),
    ("puerta", "noun", "door", True), ("ventana", "noun", "window", True), ("teléfono", "noun", "telephone", True),
    ("café", "noun", "coffee", True), ("pan", "noun", "bread", True), ("leche", "noun", "milk", True),
    ("carne", "noun", "meat", True), ("fruta", "noun", "fruit", True), ("flor", "noun", "flower", True),
    ("sol", "noun", "sun", True), ("luna", "noun", "moon", True), ("mar", "noun", "sea", True),
    ("río", "noun", "river", True), ("árbol", "noun", "tree", True), ("perder", "verb", "to lose", False),
    ("ganar", "verb", "to win/earn", False), ("jugar", "verb", "to play", False), ("cantar", "verb", "to sing", False),
    ("bailar", "verb", "to dance", False), ("correr", "verb", "to run", False), ("caminar", "verb", "to walk", False),
    ("dormir", "verb", "to sleep", False), ("abrir", "verb", "to open", False), ("cerrar", "verb", "to close", False),
    ("pagar", "verb", "to pay", False), ("viajar", "verb", "to travel", False), ("aprender", "verb", "to learn", False),
    ("enseñar", "verb", "to teach", False), ("recordar", "verb", "to remember", False), ("olvidar", "verb", "to forget", False),
    ("cambiar", "verb", "to change", False), ("mostrar", "verb", "to show", False), ("mirar", "verb", "to look at", False),
    ("escuchar", "verb", "to listen", False), ("tomar", "verb", "to take/drink", False), ("beber", "verb", "to drink", False),
    ("hoy", "adv", "today", False), ("ayer", "adv", "yesterday", False), ("aquí", "adv", "here", False),
    ("allí", "adv", "there", False), ("cerca", "adv", "near", False), ("lejos", "adv", "far", False),
    ("dentro", "adv", "inside", False), ("fuera", "adv", "outside", False), ("arriba", "adv", "up", False),
    ("abajo", "adv", "down", False), ("rápido", "adj", "fast", False), ("lento", "adj", "slow", False),
    ("caliente", "adj", "hot", True), ("frío", "adj", "cold", True), ("limpio", "adj", "clean", True),
    ("sucio", "adj", "dirty", True), ("lleno", "adj", "full", True), ("vacío", "adj", "empty", True),
    ("tres", "num", "three", False), ("cuatro", "num", "four", False), ("cinco", "num", "five", False),
    ("seis", "num", "six", False), ("siete", "num", "seven", False), ("ocho", "num", "eight", False),
    ("nueve", "num", "nine", False), ("diez", "num", "ten", False), ("primero", "num", "first", False),
    ("favor", "noun", "favor", False), ("gracias", "noun", "thanks", False), ("hola", "interj", "hello", False),
    ("adiós", "interj", "goodbye", False), ("sí", "adv", "yes", False), ("tal", "adj", "such", False),
    ("cuenta", "noun", "bill/account", False), ("precio", "noun", "price", False), ("menú", "noun", "menu", True),
    ("plato", "noun", "plate/dish", True), ("restaurante", "noun", "restaurant", True), ("hotel", "noun", "hotel", True),
    ("aeropuerto", "noun", "airport", True), ("estación", "noun", "station", True), ("billete", "noun", "ticket", True),
    ("maleta", "noun", "suitcase", True), ("habitación", "noun", "room", True), ("playa", "noun", "beach", True),
    ("tren", "noun", "train", True), ("avión", "noun", "airplane", True), ("autobús", "noun", "bus", True),
]


def _build_index() -> Tuple[List[str], Dict[str, int], Dict[str, Tuple[str, str, bool]]]:
    lemmas: List[str] = []
    rank: Dict[str, int] = {}
    meta: Dict[str, Tuple[str, str, bool]] = {}
    seen: Set[str] = set()
    for lemma, pos, gloss, concrete in _FREQ:
        if lemma in seen:
            continue
        seen.add(lemma)
        lemmas.append(lemma)
        rank[lemma] = len(lemmas)  # 1-based
        meta[lemma] = (pos, gloss, concrete)
    return lemmas, rank, meta


LEMMAS, RANK, META = _build_index()
MAX_RANK = len(LEMMAS)

# ---- coverage model ---------------------------------------------------------

_ANCHORS = sorted([(0, 0.0)] + list(DAVIES_ORAL_COVERAGE.items()))


def cumulative_coverage(n: int) -> float:
    """Cumulative fraction of oral speech covered by the top-`n` lemmas.

    Log-linear interpolation between the published Davies anchor points; beyond
    the top anchor it approaches an asymptote. cumulative_coverage(0) == 0.
    """
    if n <= 0:
        return 0.0
    top_rank, top_cov = _ANCHORS[-1]
    if n >= top_rank:
        # gentle approach toward ~0.99 for the long tail
        return min(0.995, top_cov + (0.995 - top_cov) * (1.0 - top_rank / float(n)))
    for (r0, c0), (r1, c1) in zip(_ANCHORS, _ANCHORS[1:]):
        if r0 <= n <= r1:
            if r0 == 0:
                # interpolate from (1, small) up to (r1, c1) in log space
                lo_r, lo_c = 1, 0.06
                if n <= 1:
                    return lo_c
                frac = (math.log(n) - math.log(lo_r)) / (math.log(r1) - math.log(lo_r))
                return lo_c + frac * (c1 - lo_c)
            frac = (math.log(n) - math.log(r0)) / (math.log(r1) - math.log(r0))
            return c0 + frac * (c1 - c0)
    return top_cov


def marginal_weight(rank: int) -> float:
    """Approximate share of oral speech attributable to the lemma at this rank."""
    if rank < 1:
        return 0.0
    return max(0.0, cumulative_coverage(rank) - cumulative_coverage(rank - 1))


def coverage_for_known_lemmas(known: Set[str]) -> float:
    """Fraction of oral speech the learner can lexically cover, given their known
    lemmas. Lemmas outside the corpus contribute their (small) marginal weight 0
    here — coverage is a lower bound, which is the honest direction (6.7/0.5)."""
    return min(1.0, sum(marginal_weight(RANK[l]) for l in known if l in RANK))


# ---- tokenization / lemmatization (naive, fixture-grade) --------------------

# Minimal surface->lemma map for the most common irregular/inflected forms so the
# coverage check and allowlist recognize conjugations. Extended forms fall back to
# a light suffix-stripping heuristic. This is intentionally simple and testable.
_SURFACE_TO_LEMMA: Dict[str, str] = {
    "es": "ser", "soy": "ser", "eres": "ser", "somos": "ser", "son": "ser", "era": "ser",
    "fue": "ser", "fui": "ser", "sido": "ser", "sea": "ser",
    "está": "estar", "estoy": "estar", "estás": "estar", "estamos": "estar", "están": "estar",
    "estaba": "estar", "estuve": "estar", "esté": "estar",
    "tengo": "tener", "tienes": "tener", "tiene": "tener", "tenemos": "tener", "tienen": "tener",
    "tenía": "tener", "tuve": "tener", "tenido": "tener",
    "hay": "haber", "he": "haber", "has": "haber", "ha": "haber", "hemos": "haber", "han": "haber",
    "voy": "ir", "vas": "ir", "va": "ir", "vamos": "ir", "van": "ir", "fui_ir": "ir", "iba": "ir",
    "quiero": "querer", "quieres": "querer", "quiere": "querer", "queremos": "querer", "quieren": "querer",
    "puedo": "poder", "puedes": "poder", "puede": "poder", "podemos": "poder", "pueden": "poder",
    "hago": "hacer", "haces": "hacer", "hace": "hacer", "hacemos": "hacer", "hacen": "hacer", "hecho": "hacer",
    "digo": "decir", "dice": "decir", "dicen": "decir", "dijo": "decir", "dicho": "decir",
    "veo": "ver", "ves": "ver", "ve": "ver", "vemos": "ver", "ven": "ver", "vi": "ver", "visto": "ver",
    "doy": "dar", "das": "dar", "da": "dar", "damos": "dar", "dan": "dar",
    "como_comer": "comer", "come": "comer", "comemos": "comer", "comen": "comer",
    "gusta": "gustar", "gustan": "gustar", "gustaría": "gustar",
    "una": "un", "unos": "un", "unas": "un", "la": "el", "los": "el", "las": "el",
    "del": "de", "al": "a",
}

_TOKEN_RE = re.compile(r"[a-záéíóúñü]+", re.IGNORECASE)


def lemmatize(token: str) -> str:
    t = token.lower()
    if t in _SURFACE_TO_LEMMA:
        return _SURFACE_TO_LEMMA[t]
    if t in RANK:
        return t
    # Light heuristic: strip common verb/plural endings to hit a known lemma.
    # Guards against false positives that inflate coverage (e.g. "mas"->"mar"):
    #  - drop the broad single-letter strips ("o"/"a"/"s") entirely;
    #  - require a stem of >= 3 chars before accepting a candidate.
    for suffix, repl in (("amos", "ar"), ("emos", "er"), ("imos", "ir"),
                          ("an", "ar"), ("en", "er"), ("as", "ar"), ("es", "")):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            cand = t[: -len(suffix)] + repl
            if cand in RANK:
                return cand
    return t


def tokenize(text: str) -> List[str]:
    return [m.group(0) for m in _TOKEN_RE.finditer(text)]


def text_coverage(text: str, known_lemmas: Set[str]) -> Tuple[float, List[str]]:
    """Lexical coverage of `text` by `known_lemmas` (methodology 2.4 thresholds).

    Returns (coverage_fraction, out_of_band_tokens). A running-token measure:
    coverage = known running tokens / total running tokens. This is what the
    content validator (WS-C) gates on against COVERAGE_MIN/MAX.
    """
    tokens = tokenize(text)
    if not tokens:
        return 1.0, []
    out: List[str] = []
    known_count = 0
    for tok in tokens:
        lemma = lemmatize(tok)
        if lemma in known_lemmas:
            known_count += 1
        else:
            out.append(tok)
    return known_count / len(tokens), out


def allowlist_for_max_rank(max_rank: int) -> Set[str]:
    """Frequency-band allowlist: every lemma at or below `max_rank` (7.3)."""
    return {l for l, r in RANK.items() if r <= max_rank}
