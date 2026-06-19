"""Fixture curriculum: ~50 KCs + ~200 items + acyclic prerequisite graph.

Built programmatically so it round-trips cleanly through the contracts (the WS-A
verification standard). Design choices trace to the methodology:
- Vocabulary sequenced by frequency (2.4); concrete lexemes use IMAGE cues (2.10),
  abstract ones a sparing L1 gloss (7.8).
- Vocabulary taught as chunks/collocations (1.8) and verb FORMS as their own items (2.6).
- Constructions are productive cloze/transformation items, never MCQ (2.9).
- Can-do functions are timed spontaneous production with planning-time dials (1.4).
- Phonological contrasts are HVPT minimal-pair items (3.3).
- The prerequisite graph follows the 3.5 sequence: present verb forms -> ser/estar
  -> preterite -> imperfect -> aspect contrast -> por/para -> subjunctive (chunks).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from app.contracts import (
    BKTParams,
    CEFRLevel,
    Cue,
    CueType,
    Curriculum,
    Dialect,
    Direction,
    Domain,
    Item,
    ItemType,
    KCType,
    KnowledgeComponent,
    PhonologyInfo,
    PrerequisiteGraph,
    QMatrix,
    Skill,
)
from app.data.frequency_es import META, RANK

# --------------------------------------------------------------------------- #
# Knowledge components
# --------------------------------------------------------------------------- #

# High-frequency content lexemes promoted to KCs (mix of concrete + abstract).
_LEXEME_KCS = [
    "casa", "agua", "perro", "gato", "comida", "café", "pan", "mesa", "puerta",
    "ciudad", "libro", "amigo", "padre", "madre", "dinero", "coche", "playa",
    "comer", "hablar", "querer", "trabajar", "vivir", "comprar", "necesitar",
]

_CHUNKS: List[Tuple[str, str, str, str]] = [
    # (id_suffix, label, gloss, head_lemma_for_rank)
    ("tener_ganas_de", "tener ganas de", "to feel like (doing)", "tener"),
    ("acabar_de", "acabar de + inf", "to have just (done)", "acabar"),
    ("me_da_igual", "me da igual", "I don't mind / it's all the same to me", "dar"),
    ("hay_que", "hay que + inf", "one must (do)", "haber"),
    ("por_favor", "por favor", "please", "favor"),
    ("que_tal", "¿qué tal?", "how's it going?", "tal"),
]

_CONSTRUCTIONS: List[Tuple[str, str, str, CEFRLevel]] = [
    ("ser_estar", "ser vs estar", "essential vs state/location 'to be'", CEFRLevel.A2),
    ("gender_agreement", "gender & number agreement", "el/la, -o/-a, plural agreement", CEFRLevel.A1),
    ("preterite", "preterite", "completed past actions", CEFRLevel.A2),
    ("imperfect", "imperfect", "ongoing/habitual past", CEFRLevel.B1),
    ("pret_imp_contrast", "preterite vs imperfect", "aspect contrast", CEFRLevel.B1),
    ("por_para", "por vs para", "cause/duration vs goal/recipient", CEFRLevel.B1),
    ("subjunctive_chunks", "subjunctive (chunked)", "ojalá que / espero que + subj", CEFRLevel.B1),
    ("clitic_pronouns", "clitic object pronouns", "lo/la/le placement", CEFRLevel.A2),
]

# Verb FORMS as their own items (2.6): present-indicative paradigm of top verbs,
# plus a few high-frequency preterite forms. Sequenced present-before-preterite (3.5).
_VERB_FORMS: List[Tuple[str, str, str]] = [
    ("ser_pres_3sg", "es", "ser"), ("ser_pres_1sg", "soy", "ser"),
    ("ser_pres_2sg", "eres", "ser"), ("ser_pres_3pl", "son", "ser"),
    ("estar_pres_3sg", "está", "estar"), ("estar_pres_1sg", "estoy", "estar"),
    ("estar_pres_3pl", "están", "estar"),
    ("tener_pres_1sg", "tengo", "tener"), ("tener_pres_3sg", "tiene", "tener"),
    ("tener_pres_2sg", "tienes", "tener"), ("tener_pres_3pl", "tienen", "tener"),
    ("ir_pres_1sg", "voy", "ir"), ("ir_pres_3sg", "va", "ir"), ("ir_pres_3pl", "van", "ir"),
    ("querer_pres_1sg", "quiero", "querer"), ("querer_pres_3sg", "quiere", "querer"),
    ("poder_pres_1sg", "puedo", "poder"), ("poder_pres_3sg", "puede", "poder"),
    ("hacer_pres_1sg", "hago", "hacer"), ("hacer_pres_3sg", "hace", "hacer"),
    ("decir_pres_3sg", "dice", "decir"), ("ver_pres_1sg", "veo", "ver"),
    ("dar_pres_3sg", "da", "dar"), ("comer_pres_1sg", "como", "comer"),
]

_CAN_DOS: List[Tuple[str, str, str, Domain, CEFRLevel]] = [
    ("order_food", "Order food and handle a substitution", "I can order a meal and ask to change an item", Domain.TRAVEL, CEFRLevel.A2),
    ("greet_introduce", "Greet someone and introduce yourself", "I can greet and introduce myself appropriately", Domain.GENERAL, CEFRLevel.A1),
    ("describe_weekend", "Describe your weekend and react to a friend's", "I can narrate past events and respond", Domain.GENERAL, CEFRLevel.B1),
    ("ask_directions", "Ask for and follow directions", "I can ask where something is and understand the answer", Domain.TRAVEL, CEFRLevel.A2),
    ("make_request", "Make a polite request", "I can soften a request appropriately (tú/usted)", Domain.GENERAL, CEFRLevel.A2),
]

_PHONOLOGY: List[Tuple[str, str, List[List[str]], str]] = [
    ("r_tap_trill", "tap /ɾ/ vs trill /r/", [["pero", "perro"], ["caro", "carro"], ["coro", "corro"]],
     "Tap: tongue lightly contacts the alveolar ridge once. Trill: sustained vibration."),
    ("b_v_merger", "b/v are the same sound /b/", [["baca", "vaca"], ["bello", "vello"]],
     "b and v are pronounced identically in Spanish; do not contrast them."),
    ("pure_vowels", "five pure vowels", [["misa", "mesa"], ["peso", "piso"]],
     "Spanish vowels are short and stable; avoid English diphthongization."),
    # Contrasts surfaced by the speech-layer pronunciation scorer (SL-4). Dialectal
    # ones (seseo/distinción, yeísmo, /s/-aspiration) are LOW functional load and
    # accepted across varieties (intelligibility, 4.2); /p/-/b/ is high load.
    ("p_b", "/p/ vs /b/", [["pata", "bata"], ["pino", "vino"]],
     "Voiceless unaspirated /p/ vs voiced /b/; meaning-changing (high functional load)."),
    ("seseo_distincion", "seseo vs distinción (c/z → /s/ or /θ/)", [["casa", "caza"], ["cocer", "coser"]],
     "Latin American seseo merges to /s/; Peninsular distinción uses /θ/. Both accepted."),
    ("yeismo", "yeísmo (ll/y → /ʝ/)", [["pollo", "poyo"], ["halla", "haya"]],
     "Most varieties merge ll/y to /ʝ/. Accepted variation, not an error."),
    ("s_aspiration", "syllable-final /s/ aspiration", [["esto", "ehto"], ["mismo", "mihmo"]],
     "Caribbean/southern varieties aspirate or drop syllable-final /s/. Accepted variation."),
]


def _freq_rank(lemma: str, fallback: int) -> int:
    return RANK.get(lemma, fallback)


def build_kcs() -> Dict[str, KnowledgeComponent]:
    kcs: Dict[str, KnowledgeComponent] = {}

    for lemma in _LEXEME_KCS:
        pos, gloss, concrete = META.get(lemma, ("noun", lemma, True))
        kcs[f"lex.{lemma}"] = KnowledgeComponent(
            id=f"lex.{lemma}",
            kc_type=KCType.LEXEME,
            label=lemma,
            gloss_en=gloss,
            frequency_rank=_freq_rank(lemma, 500),
            cefr_level=CEFRLevel.A1,
            skills=[Skill.SPEAKING, Skill.LISTENING, Skill.READING],
            is_concrete=concrete,
            domains=[Domain.GENERAL],
        )

    for suffix, label, gloss, head in _CHUNKS:
        kcs[f"chk.{suffix}"] = KnowledgeComponent(
            id=f"chk.{suffix}", kc_type=KCType.CHUNK, label=label, gloss_en=gloss,
            frequency_rank=_freq_rank(head, 400), cefr_level=CEFRLevel.A2,
            skills=[Skill.SPEAKING], is_concrete=False,
        )

    for suffix, label, gloss, cefr in _CONSTRUCTIONS:
        kcs[f"con.{suffix}"] = KnowledgeComponent(
            id=f"con.{suffix}", kc_type=KCType.CONSTRUCTION, label=label, gloss_en=gloss,
            cefr_level=cefr, skills=[Skill.SPEAKING, Skill.WRITING],
        )

    for suffix, form, lemma in _VERB_FORMS:
        kcs[f"vf.{suffix}"] = KnowledgeComponent(
            id=f"vf.{suffix}", kc_type=KCType.VERB_FORM, label=form,
            gloss_en=f"{lemma} (form)", frequency_rank=_freq_rank(lemma, 50),
            cefr_level=CEFRLevel.A1, skills=[Skill.SPEAKING, Skill.WRITING],
        )

    for suffix, label, gloss, domain, cefr in _CAN_DOS:
        kcs[f"func.{suffix}"] = KnowledgeComponent(
            id=f"func.{suffix}", kc_type=KCType.CAN_DO_FUNCTION, label=label, gloss_en=gloss,
            cefr_level=cefr, skills=[Skill.SPEAKING, Skill.LISTENING], domains=[domain],
        )

    for suffix, contrast, pairs, note in _PHONOLOGY:
        kcs[f"phon.{suffix}"] = KnowledgeComponent(
            id=f"phon.{suffix}", kc_type=KCType.PHONOLOGICAL_CONTRAST, label=contrast,
            cefr_level=CEFRLevel.A1, skills=[Skill.LISTENING, Skill.SPEAKING],
            phonology=PhonologyInfo(contrast=contrast, minimal_pairs=pairs, articulation_note=note),
        )

    return kcs


def build_prereq_graph(kcs: Dict[str, KnowledgeComponent]) -> PrerequisiteGraph:
    nodes = list(kcs.keys())
    edges: Dict[str, List[str]] = {}

    def link(prereq: str, dependent: str) -> None:
        edges.setdefault(prereq, [])
        if dependent not in edges[prereq]:
            edges[prereq].append(dependent)

    # present verb forms -> ser/estar contrast (representative 3sg forms only, so
    # the construction isn't over-constrained by the whole paradigm)
    link("vf.ser_pres_3sg", "con.ser_estar")
    link("vf.estar_pres_3sg", "con.ser_estar")

    # grammar sequence (3.5): ser/estar -> preterite -> imperfect -> contrast -> por/para -> subjunctive
    link("con.ser_estar", "con.preterite")
    link("con.preterite", "con.imperfect")
    link("con.preterite", "con.pret_imp_contrast")
    link("con.imperfect", "con.pret_imp_contrast")
    link("con.pret_imp_contrast", "con.por_para")
    link("con.por_para", "con.subjunctive_chunks")
    link("con.gender_agreement", "con.clitic_pronouns")

    # gender agreement is foundational for noun-bearing functions
    link("con.gender_agreement", "func.order_food")
    link("con.gender_agreement", "func.describe_weekend")

    # can-do functions depend on relevant lexemes / constructions / chunks
    link("chk.por_favor", "func.make_request")
    link("chk.que_tal", "func.greet_introduce")
    link("vf.ser_pres_1sg", "func.greet_introduce")
    link("lex.comida", "func.order_food")
    link("lex.café", "func.order_food")
    link("chk.por_favor", "func.order_food")
    link("con.pret_imp_contrast", "func.describe_weekend")
    link("lex.ciudad", "func.ask_directions")
    link("con.clitic_pronouns", "func.make_request")

    # phonology feeds speaking-heavy functions
    link("phon.r_tap_trill", "func.order_food")
    link("phon.pure_vowels", "func.greet_introduce")

    return PrerequisiteGraph(nodes=nodes, edges=edges)


# --------------------------------------------------------------------------- #
# Items  (each declares kc_ids; the Q-matrix is derived from them)
# --------------------------------------------------------------------------- #

def build_items(kcs: Dict[str, KnowledgeComponent]) -> Dict[str, Item]:
    items: Dict[str, Item] = {}
    n = 0

    def add(item: Item) -> None:
        nonlocal n
        items[item.id] = item
        n += 1

    def iid(stub: str) -> str:
        return f"item.{stub}"

    # Lexemes: productive recall (default) + a receptive first-exposure scaffold.
    for lemma in _LEXEME_KCS:
        kc = kcs[f"lex.{lemma}"]
        if kc.is_concrete:
            cue = Cue(cue_type=CueType.IMAGE, content=f"img:{lemma}")
        else:
            cue = Cue(cue_type=CueType.L1_GLOSS, content=kc.gloss_en or lemma, is_l1=True)
        add(Item(
            id=iid(f"lex_{lemma}_prod"), item_type=ItemType.PRODUCTIVE_RECALL,
            kc_ids=[kc.id], skill=Skill.SPEAKING, direction=Direction.PRODUCTIVE,
            prompt=f"Say the Spanish for this:", cue=cue, expected=[lemma],
            cefr_level=kc.cefr_level, frequency_band=kc.frequency_rank, time_limit_s=8,
        ))
        # receptive scaffold (first exposure only) — 2.2
        add(Item(
            id=iid(f"lex_{lemma}_recep"), item_type=ItemType.RECEPTIVE_RECALL,
            kc_ids=[kc.id], skill=Skill.READING, direction=Direction.RECEPTIVE,
            prompt=f"What does '{lemma}' mean?", expected=[kc.gloss_en or lemma],
            cefr_level=kc.cefr_level, frequency_band=kc.frequency_rank,
        ))
        # productive use-in-context cloze (depth, not just form-meaning; 2.5)
        add(Item(
            id=iid(f"lex_{lemma}_ctx"), item_type=ItemType.CLOZE,
            kc_ids=[kc.id], skill=Skill.WRITING, direction=Direction.PRODUCTIVE,
            prompt=f"Fill the gap with '{lemma}' in a natural sentence.",
            expected=[lemma], cefr_level=kc.cefr_level, frequency_band=kc.frequency_rank,
        ))

    # Chunks: elicited production
    for suffix, label, gloss, _head in _CHUNKS:
        kc = kcs[f"chk.{suffix}"]
        add(Item(
            id=iid(f"chk_{suffix}_a"), item_type=ItemType.ELICITED_PRODUCTION,
            kc_ids=[kc.id], skill=Skill.SPEAKING, direction=Direction.PRODUCTIVE,
            prompt=f"Use the chunk '{label}' ({gloss}) in a short sentence.",
            cue=Cue(cue_type=CueType.L2_DEFINITION, content=gloss),
            target_form=label, cefr_level=kc.cefr_level, frequency_band=kc.frequency_rank,
            planning_time_s=10,
        ))
        add(Item(
            id=iid(f"chk_{suffix}_cloze"), item_type=ItemType.CLOZE,
            kc_ids=[kc.id], skill=Skill.WRITING, direction=Direction.PRODUCTIVE,
            prompt=f"Fill the gap with the chunk meaning '{gloss}'.",
            target_form=label, cefr_level=kc.cefr_level, frequency_band=kc.frequency_rank,
        ))

    # Constructions: cloze + transformation (productive, retrieval-valid; 2.9)
    construction_examples = {
        "ser_estar": [("La sopa ___ caliente.", "está"), ("Él ___ médico.", "es")],
        "gender_agreement": [("la___ casa___ (blanco)", "la casa blanca"), ("los___ libro___ (rojo)", "los libros rojos")],
        "preterite": [("Ayer (yo) ___ (comer) paella.", "comí"), ("Ella ___ (hablar) con él.", "habló")],
        "imperfect": [("De niño, (yo) ___ (vivir) en Madrid.", "vivía"), ("Siempre ___ (haber) gente.", "había")],
        "pret_imp_contrast": [("Mientras ___ (comer), sonó el teléfono.", "comía"), ("Cuando llegué, ella ___ (dormir).", "dormía")],
        "por_para": [("Gracias ___ tu ayuda.", "por"), ("Este regalo es ___ ti.", "para")],
        "subjunctive_chunks": [("Espero que ___ (venir, tú).", "vengas"), ("Ojalá que ___ (hacer) sol.", "haga")],
        "clitic_pronouns": [("¿El libro? Yo ___ tengo. (lo/la)", "lo"), ("A María ___ di el regalo. (le/lo)", "le")],
    }
    for suffix, label, gloss, cefr in _CONSTRUCTIONS:
        kc = kcs[f"con.{suffix}"]
        for j, (stem, ans) in enumerate(construction_examples.get(suffix, [(f"{label} example", label)])):
            add(Item(
                id=iid(f"con_{suffix}_cloze{j}"), item_type=ItemType.CLOZE,
                kc_ids=[kc.id], skill=Skill.WRITING, direction=Direction.PRODUCTIVE,
                prompt=f"Complete ({label}): {stem}", expected=[ans],
                target_form=label, cefr_level=kc.cefr_level,
            ))
        add(Item(
            id=iid(f"con_{suffix}_trans"), item_type=ItemType.TRANSFORMATION,
            kc_ids=[kc.id], skill=Skill.WRITING, direction=Direction.PRODUCTIVE,
            prompt=f"Transform the sentence to apply: {label}.",
            target_form=label, cefr_level=kc.cefr_level,
        ))

    # Verb forms: cloze-in-context + timed production (2.6)
    for suffix, form, lemma in _VERB_FORMS:
        kc = kcs[f"vf.{suffix}"]
        add(Item(
            id=iid(f"vf_{suffix}_cloze"), item_type=ItemType.CLOZE,
            kc_ids=[kc.id], skill=Skill.WRITING, direction=Direction.PRODUCTIVE,
            prompt=f"Conjugate '{lemma}' to the needed form in context.",
            expected=[form], target_form=form, cefr_level=kc.cefr_level,
            frequency_band=kc.frequency_rank,
        ))
        add(Item(
            id=iid(f"vf_{suffix}_timed"), item_type=ItemType.PRODUCTIVE_RECALL,
            kc_ids=[kc.id], skill=Skill.SPEAKING, direction=Direction.PRODUCTIVE,
            prompt=f"Quick! Produce the form '{form}' of {lemma}.",
            expected=[form], cefr_level=kc.cefr_level, time_limit_s=5,  # automatization (1.7)
            frequency_band=kc.frequency_rank,
        ))

    # Can-do functions: spontaneous production (timed, planning dial) + comprehension check
    can_do_targets = {
        "order_food": ["lex.comida", "lex.café", "chk.por_favor"],
        "greet_introduce": ["vf.ser_pres_1sg", "chk.que_tal"],
        "describe_weekend": ["con.pret_imp_contrast"],
        "ask_directions": ["lex.ciudad"],
        "make_request": ["chk.por_favor", "con.clitic_pronouns"],
    }
    for suffix, label, gloss, domain, cefr in _CAN_DOS:
        kc = kcs[f"func.{suffix}"]
        kc_ids = [kc.id] + [k for k in can_do_targets.get(suffix, []) if k in kcs]
        # fluency-target task: planning OFF + time pressure (CAF trade-off, 1.4)
        add(Item(
            id=iid(f"func_{suffix}_spont"), item_type=ItemType.SPONTANEOUS_PRODUCTION,
            kc_ids=kc_ids, skill=Skill.SPEAKING, direction=Direction.PRODUCTIVE,
            prompt=f"Task: {label}. Speak for ~30 seconds.",
            cefr_level=kc.cefr_level, planning_time_s=0, time_limit_s=30,
        ))
        # accuracy/complexity variant: planning ON (same function, different dial)
        add(Item(
            id=iid(f"func_{suffix}_planned"), item_type=ItemType.SPONTANEOUS_PRODUCTION,
            kc_ids=kc_ids, skill=Skill.WRITING, direction=Direction.PRODUCTIVE,
            prompt=f"Task: {label}. You have 60s to plan, then write your response.",
            cefr_level=kc.cefr_level, planning_time_s=60, time_limit_s=180,
        ))
        add(Item(
            id=iid(f"func_{suffix}_comp"), item_type=ItemType.COMPREHENSION_CHECK,
            kc_ids=[kc.id], skill=Skill.LISTENING, direction=Direction.RECEPTIVE,
            prompt=f"Listen to the dialogue ({label}) and answer the gist question.",
            cefr_level=kc.cefr_level,
        ))

    # Phonology: HVPT minimal-pair perception (non-gating; 3.3 / 4.2)
    for suffix, contrast, pairs, _note in _PHONOLOGY:
        kc = kcs[f"phon.{suffix}"]
        for j, pair in enumerate(pairs):
            add(Item(
                id=iid(f"phon_{suffix}_mp{j}"), item_type=ItemType.MINIMAL_PAIR,
                kc_ids=[kc.id], skill=Skill.LISTENING, direction=Direction.RECEPTIVE,
                prompt=f"Which word did you hear? ({contrast})",
                expected=pair, cefr_level=kc.cefr_level, requires_audio=True,
            ))

    # Dictation (bottom-up listening; 5.2) for a few lexemes
    for lemma in ["agua", "perro", "ciudad", "café", "libro", "mesa"]:
        kc = kcs[f"lex.{lemma}"]
        add(Item(
            id=iid(f"dict_{lemma}"), item_type=ItemType.DICTATION,
            kc_ids=[kc.id], skill=Skill.LISTENING, direction=Direction.RECEPTIVE,
            prompt="Transcribe what you hear.", expected=[lemma],
            cefr_level=kc.cefr_level, requires_audio=True,
        ))

    # Elicited-imitation placement items (0.3): increasing length/complexity.
    ei_sentences = [
        ("La casa es grande.", CEFRLevel.A1, ["lex.casa", "vf.ser_pres_3sg"]),
        ("Quiero un café, por favor.", CEFRLevel.A1, ["chk.por_favor", "lex.café"]),
        ("Mi amigo vive en la ciudad.", CEFRLevel.A2, ["lex.amigo", "lex.ciudad"]),
        ("Ayer comí paella con mi familia.", CEFRLevel.A2, ["con.preterite"]),
        ("Cuando era niño, vivía cerca del mar.", CEFRLevel.B1, ["con.imperfect"]),
        ("Espero que vengas a la fiesta esta noche.", CEFRLevel.B1, ["con.subjunctive_chunks"]),
        ("Si hubiera sabido, te lo habría dicho antes.", CEFRLevel.B2, ["con.clitic_pronouns"]),
        ("Aunque estaba cansado, siguió trabajando hasta tarde.", CEFRLevel.B2, ["con.pret_imp_contrast"]),
    ]
    for j, (sent, cefr, kc_ids) in enumerate(ei_sentences):
        present = [k for k in kc_ids if k in kcs] or ["lex.casa"]
        add(Item(
            id=iid(f"ei_{j:02d}"), item_type=ItemType.ELICITED_IMITATION,
            kc_ids=present, skill=Skill.SPEAKING, direction=Direction.RECEPTIVE,
            prompt="Listen and repeat exactly.", expected=[sent], cefr_level=cefr,
            requires_audio=True, time_limit_s=15,
        ))

    # C-test placement items (0.3): second half of every 2nd word deleted (modeled here
    # as a gapped passage the learner restores). Receptive-family measure.
    c_test_passages = [
        ("Me llamo Ana y vi__ en Madrid. Tra__ en una escuela.", CEFRLevel.A2,
         ["lex.vivir", "lex.trabajar"], ["vivo", "trabajo"]),
        ("Ayer fui al mer__ y com__ pan y fru__.", CEFRLevel.A2,
         ["con.preterite", "lex.comprar"], ["mercado", "compré", "fruta"]),
        ("Cu__ era pequeño, me gus__ jugar en el parque.", CEFRLevel.B1,
         ["con.imperfect"], ["cuando", "gustaba"]),
    ]
    for j, (passage, cefr, kc_ids, restored) in enumerate(c_test_passages):
        present = [k for k in kc_ids if k in kcs] or ["lex.casa"]
        add(Item(
            id=iid(f"ctest_{j:02d}"), item_type=ItemType.C_TEST,
            kc_ids=present, skill=Skill.READING, direction=Direction.RECEPTIVE,
            prompt=f"Restore the missing word-halves: {passage}", expected=restored,
            cefr_level=cefr,
        ))

    # Reading-while-listening / graded comprehensible-input items (Sec 9.3; 3.2; 7.6),
    # each paired with a comprehension check (7.7). Content is curated and in-band.
    rwl_texts = [
        ("Hola. Me llamo Sofía. Vivo en una casa pequeña en la ciudad. Tengo un perro y un gato.",
         CEFRLevel.A1, 1000, ["lex.casa", "lex.ciudad", "lex.perro", "lex.gato"]),
        ("Cada día voy a un café cerca de mi trabajo. Como pan con café y leo un libro.",
         CEFRLevel.A1, 1000, ["lex.café", "lex.pan", "lex.libro", "lex.trabajar"]),
        ("El fin de semana mi amigo y yo fuimos a la playa. Hacía sol y el agua estaba caliente.",
         CEFRLevel.A2, 2000, ["lex.playa", "lex.agua", "con.pret_imp_contrast"]),
    ]
    for j, (text, cefr, band, kc_ids) in enumerate(rwl_texts):
        present = [k for k in kc_ids if k in kcs] or ["lex.casa"]
        add(Item(
            id=iid(f"rwl_{j:02d}"), item_type=ItemType.RECEPTIVE_RECALL,
            kc_ids=present, skill=Skill.READING, direction=Direction.RECEPTIVE,
            prompt=f"Read while listening: {text}", cefr_level=cefr,
            frequency_band=band, requires_audio=True,
        ))
        add(Item(
            id=iid(f"rwl_{j:02d}_comp"), item_type=ItemType.COMPREHENSION_CHECK,
            kc_ids=present[:1], skill=Skill.READING, direction=Direction.RECEPTIVE,
            prompt="Comprehension: answer the gist question about the passage.",
            cefr_level=cefr, frequency_band=band,
        ))

    return items


def build_qmatrix(items: Dict[str, Item]) -> QMatrix:
    qm = QMatrix()
    for item in items.values():
        # equal weight across an item's KCs (multi-skill items are PFA-friendly).
        # Unrounded so the weights sum to 1.0 within float epsilon.
        w = 1.0 / len(item.kc_ids)
        qm.add(item.id, {kc_id: w for kc_id in item.kc_ids})
    return qm


def build_curriculum() -> Tuple[Curriculum, Dict[str, Item]]:
    kcs = build_kcs()
    items = build_items(kcs)
    qm = build_qmatrix(items)
    prereq = build_prereq_graph(kcs)
    curr = Curriculum(kcs=kcs, q_matrix=qm, prereq_graph=prereq)
    return curr, items


# Convenience singletons (built once on import)
CURRICULUM, ITEMS = build_curriculum()
