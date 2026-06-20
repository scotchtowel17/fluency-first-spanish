"""Session orchestrator — the integration spine (Workstream E).

Holds per-learner state in memory and wires the deterministic engine (sequencing
+ write path), the content guards, the production/feedback loop, and the eval
detectors behind the REST API. It contains NO pedagogy of its own: it delegates
sequencing to the policy, mastery to BKT, scheduling to FSRS, feedback to the CF
engine, and progress to the dashboard builder.

Notable integration decisions (from the workstream integrator notes):
- Items are DEEP-COPIED per learner so the engine's in-place Elo-difficulty update
  cannot drift the shared global item bank across learners.
- The orchestrator logs ATTEMPT and MEASUREMENT events (with numeric payloads) so
  the eval/Goodhart harness can replay and compute delayed gain.
- The unit's single focused form (Item.target_form) is set here for production
  tasks (build_task leaves it None by design).
"""
from __future__ import annotations

import base64
import binascii
import functools
import os
import re
import tempfile
import threading
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

# FastAPI runs these sync endpoints in a threadpool, so the in-memory store is
# shared across worker threads. A single re-entrant lock serializes all state
# mutations (each op is sub-millisecond, so throughput is ample) — eliminating
# learner-id collisions and dict-mutation races. A per-learner lock would scale
# better; the global lock is the simplest correct choice for this slice.
_STORE_LOCK = threading.RLock()


def _synchronized(fn):
    @functools.wraps(fn)
    def _wrap(*args, **kwargs):
        with _STORE_LOCK:
            return fn(*args, **kwargs)

    return _wrap

from app.api import schemas as S
from app.contracts import (
    Attempt,
    CEFRLevel,
    Cue,
    Direction,
    Event,
    EventLog,
    EventType,
    Item,
    ItemType,
    KCType,
    LearnerModelState,
    NeedsProfile,
)
from app.data import build_curriculum
from app.engine import SequencingPolicy, update_after_attempt
from app.onboarding.dashboard import build_dashboard
from app.onboarding.needs import build_needs_profile
from app.onboarding.placement import (
    cefr_to_difficulty,
    finalize_placement,
    placement_battery,
    score_placement_item,
)
from app.production import (
    UtteranceAnnotation,
    build_task,
    close_loop,
    decide_feedback,
    extract_fluency,
    score_production,
    update_running_fluency,
)
from app.production.feedback import FeedbackDecision
# Speech layer: only the SUBPROCESS adapter is imported (no GPL / parselmouth in
# the app process). engine primitives are reused for confidence-gated KC updates.
from app.speech_adapter import analyze_recording, to_fluency_metrics
from app.engine import rating_from_outcome as _fsrs_rating
from app.engine import review as _fsrs_review
from app.engine import update_bkt as _update_bkt
# speech.privacy is GPL-FREE (imports only app.contracts + pydantic; no parselmouth),
# so the app may use the audited retention gate rather than reimplementing it inline.
from speech.privacy import ConsentRecord as _ConsentRecord
from speech.privacy import RetentionPolicy as _RetentionPolicy
from speech.privacy import should_store_audio as _should_store_audio

# Curriculum + canonical item bank are shared, read-only references.
CURRICULUM, _ITEMS = build_curriculum()
_POLICY = SequencingPolicy()

# Speech-layer policy constants.
_SPEECH_CONF_FLOOR = 0.6   # confidence floor to update a phonological KC (gated)
_PHONEME_ENABLED = False    # user-facing phoneme scores OFF (feature flag + benchmark gate, Stage 2)
_PHONEME_GATE = {"phoneme_pcc_min": 0.6, "utterance_pcc_min": 0.7, "max_dialect_fp": 0.02}
_HIST_CAP = 200
# Stage-1 retention policy: store_raw_audio=False => no biometric audio is ever
# retained (no managed encrypted store yet). should_store_audio is fail-closed.
_RETENTION = _RetentionPolicy(store_raw_audio=False, retention_days=0)

# Per-can-do unit focus form (the single form the debrief prompts on) + message keywords.
_CANDO_TARGET_FORM = {
    "func.order_food": "quería",
    "func.greet_introduce": "soy",
    "func.describe_weekend": "fui",
    "func.ask_directions": "está",
    "func.make_request": "podría",
}
_CANDO_KEYWORDS = {
    "func.order_food": ["quiero", "queria", "por", "favor", "cafe", "comida"],
    "func.greet_introduce": ["hola", "soy", "me", "llamo"],
    "func.describe_weekend": ["fui", "fin", "semana", "fue"],
    "func.ask_directions": ["donde", "esta", "calle", "como"],
    "func.make_request": ["podria", "favor", "puede"],
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", " ", s).strip()


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #

@dataclass
class LearnerSession:
    learner_id: str
    model: LearnerModelState
    items: Dict[str, Item]  # per-learner deep copy
    log: EventLog = field(default_factory=EventLog)
    placement_order: List[str] = field(default_factory=list)
    placement_idx: int = 0
    placement_records: List[dict] = field(default_factory=list)
    last_attempt: Optional[Attempt] = None
    production_item: Optional[Item] = None
    production_decision: Optional[FeedbackDecision] = None
    consent: Optional[dict] = None  # {consented, allow_training, is_minor}
    speech_prior: Optional[dict] = None  # for the re-record compare loop


class SessionStore:
    def __init__(self) -> None:
        self._sessions: Dict[str, LearnerSession] = {}
        self._counter = 0

    def get(self, learner_id: str) -> LearnerSession:
        if learner_id not in self._sessions:
            raise KeyError(f"unknown learner {learner_id}")
        return self._sessions[learner_id]

    def create(self, req: S.OnboardingRequest) -> str:
        with _STORE_LOCK:
            self._counter += 1
            learner_id = f"L{self._counter:04d}"
        now = _now()
        needs: NeedsProfile = build_needs_profile(
            req.dialect, req.formality, req.domains, req.ideal_l2_self,
            req.production_onset, CURRICULUM,
        )
        model = LearnerModelState(learner_id=learner_id, created_at=now, updated_at=now, needs=needs)
        # Per-learner item instances so the engine's in-place elo_difficulty update
        # stays isolated. A SHALLOW copy suffices and is ~8x cheaper than deep: the
        # only field the engine mutates is the scalar elo_difficulty (a new attribute
        # binding on each learner's own instance); nested cue/expected/kc_ids are
        # read-only. Seed cold-start difficulty from CEFR (measurement-model prior).
        items = {iid: it.model_copy() for iid, it in _ITEMS.items()}
        for it in items.values():
            it.elo_difficulty = cefr_to_difficulty(it.cefr_level)
        sess = LearnerSession(
            learner_id=learner_id, model=model, items=items,
            placement_order=[it.id for it in placement_battery(items)],
        )
        self._sessions[learner_id] = sess
        sess.log.append(Event(type=EventType.NEEDS_ANALYSIS_DONE, learner_id=learner_id,
                              timestamp=now, payload={"domains": [d.value for d in needs.domains]}))
        return learner_id


STORE = SessionStore()


# --------------------------------------------------------------------------- #
# Grading (practice items)
# --------------------------------------------------------------------------- #

def _grade(item: Item, response: str) -> Tuple[bool, float]:
    """Deterministic grading for practice items (slice-grade, no NLU)."""
    r = _norm(response)
    if item.item_type == ItemType.MINIMAL_PAIR:
        # discrimination check: the first option is the 'played' word (3.3)
        target = _norm(item.expected[0]) if item.expected else ""
        return (r == target and r != "", 1.0 if (r == target and r != "") else 0.0)
    if not item.expected:
        # comprehension / open input: lenient gist credit for a non-empty answer (slice simplification)
        ok = bool(r)
        return (ok, 0.7 if ok else 0.0)
    # productive recall / cloze / transformation / dictation
    best = 0.0
    for exp in item.expected:
        e_tokens = _norm(exp).split()
        if not e_tokens:
            continue
        if _norm(exp) == r:
            best = 1.0
            break
        hits = sum(1 for t in e_tokens if t in r.split())
        best = max(best, hits / len(e_tokens))
    return (best >= 0.6, round(best, 3))


def _to_item_view(item: Item) -> S.ItemView:
    cue = None
    if item.cue is not None:
        cue = S.CueView(cue_type=item.cue.cue_type.value, content=item.cue.content, is_l1=item.cue.is_l1)
    options = list(item.expected) if item.item_type == ItemType.MINIMAL_PAIR else None
    return S.ItemView(
        id=item.id, item_type=item.item_type.value, skill=item.skill.value,
        direction=item.direction.value, prompt=item.prompt, cue=cue,
        frequency_band=item.frequency_band, cefr_level=item.cefr_level.value,
        planning_time_s=item.planning_time_s, time_limit_s=item.time_limit_s,
        target_form=item.target_form, options=options,
    )


# --------------------------------------------------------------------------- #
# Placement (0.3)
# --------------------------------------------------------------------------- #

@_synchronized
def placement_next(learner_id: str) -> S.PlacementNextResponse:
    sess = STORE.get(learner_id)
    total = len(sess.placement_order)
    if sess.placement_idx >= total:
        # Finalize EXACTLY ONCE; this GET is idempotent after completion (re-calls
        # must not re-seed ability / re-emit baseline events).
        if sess.model.placement is None:
            result = finalize_placement(sess.placement_records)
            now = _now()
            result.measured_at = now
            sess.model.placement = result
            sess.model.elo.ability = result.initial_ability  # seed cold-start ability
            sess.log.append(Event(type=EventType.PLACEMENT_DONE, learner_id=learner_id, timestamp=now,
                                  payload={"estimated_cefr": result.estimated_cefr.value}))
            # pre-measurement for the Goodhart harness (delayed-gain baseline)
            sess.log.append(Event(type=EventType.MEASUREMENT, learner_id=learner_id, timestamp=now,
                                  payload={"ei": result.ei_score, "c_test": result.c_test_score, "fluency": 0.0}))
        result = sess.model.placement
        return S.PlacementNextResponse(
            done=True, index=total, total=total,
            result=S.PlacementResultView(
                ei_score=result.ei_score, c_test_score=result.c_test_score,
                estimated_cefr=result.estimated_cefr.value, initial_ability=result.initial_ability,
            ),
        )
    item = sess.items[sess.placement_order[sess.placement_idx]]
    return S.PlacementNextResponse(done=False, index=sess.placement_idx, total=total, item=_to_item_view(item))


@_synchronized
def placement_respond(learner_id: str, item_id: str, response: str) -> dict:
    sess = STORE.get(learner_id)
    item = sess.items[item_id]
    score, correct = score_placement_item(item, response)
    sess.placement_records.append({
        "item_type": item.item_type.value,
        "cefr": item.cefr_level.value,
        "difficulty": cefr_to_difficulty(item.cefr_level),
        "score": score,
        "correct": correct,
    })
    sess.placement_idx += 1
    return {"accepted": True, "score": score}


# --------------------------------------------------------------------------- #
# Session / practice
# --------------------------------------------------------------------------- #

@_synchronized
def session_next(learner_id: str) -> S.SessionNextResponse:
    sess = STORE.get(learner_id)
    now = _now()
    decision = _POLICY.select_next(sess.model, CURRICULUM, sess.items, now, last_attempt=sess.last_attempt)
    if decision is None:
        return S.SessionNextResponse(done=True)
    item = sess.items[decision.item_id]
    sess.log.append(Event(type=EventType.ITEM_SERVED, learner_id=learner_id, timestamp=now,
                          payload={"item_id": item.id, "kind": decision.kind, "kc_id": decision.kc_id}))
    return S.SessionNextResponse(
        done=False, item=_to_item_view(item), kind=decision.kind, reason=decision.reason,
        predicted_success=decision.predicted_success, kc_id=decision.kc_id,
    )


def _build_error(item: Item) -> dict:
    is_construction = any(kc in CURRICULUM.kcs and CURRICULUM.kcs[kc].kc_type in
                          (KCType.CONSTRUCTION, KCType.VERB_FORM) for kc in item.kc_ids)
    correction = item.expected[0] if item.expected else None
    return {
        "category": "grammar" if is_construction else "lexical",
        "error_type": "grammar" if is_construction else "lexical",
        "target_form": item.target_form or (correction if is_construction else None),
        "is_target_form": bool(item.target_form),
        "correction": correction,
        "acceptable": False,
        "dialectal": False,
        "impairs_intelligibility": False,
        "rule_id": None,
        "description": f"Expected «{correction}»." if correction else "Review the form.",
    }


@_synchronized
def session_attempt(learner_id: str, req: S.AttemptRequest) -> S.AttemptResponse:
    sess = STORE.get(learner_id)
    item = sess.items[req.item_id]
    now = _now()
    # The "focus" KC for reporting is the first kc_id whose prerequisites are met
    # — i.e. the one the engine will actually advance (a multi-KC item's first KC
    # may be a prereq-gated co-KC that the write path correctly skips).
    mastered_now = sess.model.mastered_kcs()
    primary = next(
        (k for k in item.kc_ids
         if CURRICULUM.prereq_graph.prerequisites_of(k).issubset(mastered_now)),
        item.kc_ids[0],
    )
    prior = sess.model.bkt.get(primary)
    is_first = prior is None or prior.opportunities == 0
    pre_mastery = prior.p_mastery if prior else (
        CURRICULUM.kcs[primary].default_bkt.p_init if primary in CURRICULUM.kcs else 0.15)

    correct, score = _grade(item, req.response)
    attempt = Attempt(
        item_id=item.id, kc_ids=list(item.kc_ids), learner_id=learner_id,
        item_type=item.item_type, skill=item.skill, response=req.response,
        correct=correct, score=score, latency_ms=req.latency_ms,
        planning_time_used_s=req.planning_time_used_s, is_first_exposure=is_first,
        timestamp=now, pre_mastery=pre_mastery,
    )
    events = update_after_attempt(sess.model, item, attempt, now, CURRICULUM)
    for ev in events:
        sess.log.append(ev)
    # ATTEMPT event for the eval harness (numeric payload)
    sess.log.append(Event(type=EventType.ATTEMPT, learner_id=learner_id, timestamp=now, payload={
        "item_id": item.id, "kc_id": primary, "score": score, "correct": correct,
        "latency_ms": req.latency_ms, "item_type": item.item_type.value,
    }))
    sess.last_attempt = attempt
    # accrue time toward the FSI roadmap + input hours
    sess.model.learning_minutes += 0.5
    if item.skill.value in ("listening", "reading") and item.item_type in (
        ItemType.RECEPTIVE_RECALL, ItemType.COMPREHENSION_CHECK, ItemType.DICTATION):
        sess.model.input_minutes += 1.0

    post = sess.model.bkt.get(primary)
    post_mastery = post.p_mastery if post else pre_mastery
    mastered = bool(post and post.mastered)
    feedback_view: Optional[S.FeedbackView] = None
    if not correct and item.item_type not in (ItemType.COMPREHENSION_CHECK,):
        level = sess.model.placement.estimated_cefr if sess.model.placement else CEFRLevel.A1
        decision = decide_feedback(
            _build_error(item), phase="controlled", unit_target_form=item.target_form,
            is_slip=attempt.was_slip, learner_level=level,
        )
        sess.log.append(Event(type=EventType.CF_DELIVERED, learner_id=learner_id, timestamp=now,
                              payload={"cf_type": decision.cf_type.value, "timing": decision.timing.value}))
        if decision.cf_type.value != "none":
            feedback_view = S.FeedbackView(
                cf_type=decision.cf_type.value, timing=decision.timing.value, message=decision.message,
                requires_reproduction=decision.requires_reproduction,
                reproduction_prompt=decision.reproduction_prompt, target_form=decision.target_form,
            )
    hint = None
    if item.expected and item.item_type != ItemType.MINIMAL_PAIR:
        hint = ("Correct." if correct else "Expected: ") + ("" if correct else item.expected[0])

    return S.AttemptResponse(
        correct=correct, score=score, kc_id=primary,
        pre_mastery=round(pre_mastery, 3), post_mastery=round(post_mastery, 3),
        mastered=mastered, was_slip=attempt.was_slip, expected_hint=hint,
        feedback=feedback_view, events=[e.type.value for e in events],
    )


# --------------------------------------------------------------------------- #
# Production / speaking
# --------------------------------------------------------------------------- #

@_synchronized
def production_tasks(learner_id: str) -> S.TasksResponse:
    sess = STORE.get(learner_id)
    target = sess.model.needs.target_can_dos or [
        kc.id for kc in CURRICULUM.kcs.values() if kc.kc_type == KCType.CAN_DO_FUNCTION]
    tasks = []
    for kc_id in target:
        kc = CURRICULUM.kcs.get(kc_id)
        if kc:
            tasks.append(S.TaskOption(kc_id=kc_id, label=kc.label))
    return S.TasksResponse(tasks=tasks)


@_synchronized
def production_start(learner_id: str, req: S.ProductionStartRequest) -> S.ProductionStartResponse:
    sess = STORE.get(learner_id)
    kc = CURRICULUM.kcs[req.can_do_kc]
    item = build_task(kc, req.caf_target)
    item.target_form = _CANDO_TARGET_FORM.get(req.can_do_kc)  # unit owns the focused form
    sess.production_item = item
    sess.log.append(Event(type=EventType.SESSION_START, learner_id=learner_id, timestamp=_now(),
                          payload={"production_task": req.can_do_kc, "caf": req.caf_target}))
    return S.ProductionStartResponse(item=S.ProductionTaskView(
        id=item.id, prompt=item.prompt, planning_time_s=item.planning_time_s,
        time_limit_s=item.time_limit_s, target_form=item.target_form,
    ))


def _annotation_from_text(transcript: str) -> UtteranceAnnotation:
    """Synthesize a fluency annotation from typed text standing in for audio.

    Deterministic heuristic for the slice: syllables ~= vowel-groups; pauses from
    punctuation; filled pauses from native fillers (este/pues/eh/o sea); repairs
    from '...'. Real audio would replace this with ASR + forced alignment."""
    words = re.findall(r"[a-záéíóúñü]+", transcript.lower())
    syllables = sum(max(1, len(re.findall(r"[aeiouáéíóú]+", w))) for w in words)
    fillers = sum(transcript.lower().count(f) for f in ("este ", "pues ", "eh ", "o sea"))
    silent = transcript.count(",") + transcript.count(";")
    mid_clause = transcript.count(",")
    end_clause = transcript.count(".") + transcript.count("?") + transcript.count("!")
    repairs = transcript.count("...") + transcript.count("—")
    # rough timing model: ~3.5 syll/s phonation, each pause ~0.6s
    phonation = max(0.5, syllables / 3.5)
    total = phonation + 0.6 * (silent + fillers)
    # split syllables into runs at each pause
    n_pauses = max(1, silent + fillers + end_clause)
    run = max(1, syllables // (n_pauses + 1))
    runs = [run] * (n_pauses + 1)
    return UtteranceAnnotation(
        syllable_count=syllables, phonation_time_s=phonation, total_time_s=total, runs=runs,
        silent_pauses=silent, filled_pauses=fillers, mid_clause_pauses=mid_clause,
        end_clause_pauses=end_clause, repairs=repairs,
    )


@_synchronized
def production_submit(learner_id: str, req: S.ProductionSubmitRequest) -> S.ProductionSubmitResponse:
    sess = STORE.get(learner_id)
    item = sess.production_item
    if item is None or item.id != req.item_id:
        raise KeyError("no active production task")
    now = _now()
    can_do_kc = next((k for k in item.kc_ids if k.startswith("func.")), item.kc_ids[0])
    keywords = _CANDO_KEYWORDS.get(can_do_kc)
    scored = score_production(req.transcript, target_form=item.target_form, expected_keywords=keywords)

    ann = _annotation_from_text(req.transcript)
    metrics = extract_fluency(ann)
    sess.model.fluency = update_running_fluency(sess.model.fluency, metrics)
    acc_now = sess.model.rolling_accuracy.mean() or 0.0
    # paired (speed, accuracy) on ONE timeline so the divergence guard compares
    # like-for-like observations rather than two differently-cadenced lists (0.5).
    # Bounded to a recent window so a long-lived session can't grow memory without
    # limit (and divergence is then a recent-trend check, which is what we want).
    _FLUENCY_HISTORY_CAP = 200
    sess.model.articulation_rate_history.append(metrics.articulation_rate)
    sess.model.fluency_accuracy_pairs.append([metrics.articulation_rate, acc_now])
    if len(sess.model.articulation_rate_history) > _FLUENCY_HISTORY_CAP:
        sess.model.articulation_rate_history = sess.model.articulation_rate_history[-_FLUENCY_HISTORY_CAP:]
    if len(sess.model.fluency_accuracy_pairs) > _FLUENCY_HISTORY_CAP:
        sess.model.fluency_accuracy_pairs = sess.model.fluency_accuracy_pairs[-_FLUENCY_HISTORY_CAP:]
    sess.model.learning_minutes += (item.time_limit_s or 30) / 60.0 + item.planning_time_s / 60.0
    sess.log.append(Event(type=EventType.FLUENCY_SAMPLE, learner_id=learner_id, timestamp=now, payload={
        "articulation_rate": metrics.articulation_rate, "mean_length_of_run": metrics.mean_length_of_run,
        "mid_clause_pause_ratio": metrics.mid_clause_pause_ratio,
    }))
    # post-task MEASUREMENT so the Goodhart harness can compute delayed/transfer
    # gain (the north-star metric) as post - pre against the placement baseline.
    sess.log.append(Event(type=EventType.MEASUREMENT, learner_id=learner_id, timestamp=now, payload={
        "ei": acc_now, "c_test": sess.model.rolling_comprehension.mean() or 0.0,
        "fluency": metrics.articulation_rate,
    }))

    debrief_view: Optional[S.FeedbackView] = None
    decision: Optional[FeedbackDecision] = None
    if scored["communication_score"] < 1.0 and item.target_form:
        level = sess.model.placement.estimated_cefr if sess.model.placement else CEFRLevel.A1
        tf_used = _norm(item.target_form) in set(_norm(req.transcript).split())
        if tf_used:
            # Target form WAS attempted: the message got across; remaining issues are
            # minor/global -> RECAST (flow-preserving), per 4.5. (unit_target_form=None
            # so decide_feedback routes off-target.)
            error = {
                "category": "lexical", "error_type": "lexical", "target_form": item.target_form,
                "is_target_form": False, "correction": item.target_form, "acceptable": False,
                "dialectal": False, "impairs_intelligibility": False, "rule_id": None,
                "description": "minor phrasing could be more idiomatic",
            }
            unit_tf = None
        else:
            # Target form missing: output-pushing PROMPT on the unit's focused form.
            error = {
                "category": "grammar", "error_type": "grammar", "target_form": item.target_form,
                "is_target_form": True, "correction": item.target_form, "acceptable": False,
                "dialectal": False, "impairs_intelligibility": False, "rule_id": None,
                "description": f"Use the target form «{item.target_form}» for this function.",
            }
            unit_tf = item.target_form
        decision = decide_feedback(error, phase="free", unit_target_form=unit_tf,
                                   is_slip=False, learner_level=level)
        sess.log.append(Event(type=EventType.CF_DELIVERED, learner_id=learner_id, timestamp=now,
                              payload={"cf_type": decision.cf_type.value, "timing": decision.timing.value}))
        if decision.cf_type.value != "none":
            debrief_view = S.FeedbackView(
                cf_type=decision.cf_type.value, timing=decision.timing.value, message=decision.message,
                requires_reproduction=decision.requires_reproduction,
                reproduction_prompt=decision.reproduction_prompt, target_form=decision.target_form,
            )
    sess.production_decision = decision

    # can-do demonstrated via production (measured evidence)
    if scored["met_task"]:
        from app.contracts import CanDoStatus
        sess.model.can_dos[can_do_kc] = CanDoStatus(
            kc_id=can_do_kc, achieved=True,
            evidence=f"production task {item.id} (comm {scored['communication_score']:.2f})",
            last_demonstrated=now,
        )

    return S.ProductionSubmitResponse(
        communication_score=round(scored["communication_score"], 3),
        fluency_metrics=S.FluencyView(
            articulation_rate=metrics.articulation_rate, mean_length_of_run=metrics.mean_length_of_run,
            mid_clause_pause_ratio=metrics.mid_clause_pause_ratio, silent_pause_ratio=metrics.silent_pause_ratio,
            filled_pause_ratio=metrics.filled_pause_ratio, repair_rate=metrics.repair_rate,
        ),
        debrief=debrief_view,
    )


@_synchronized
def production_reproduce(learner_id: str, req: S.ReproduceRequest) -> S.ReproduceResponse:
    sess = STORE.get(learner_id)
    decision = sess.production_decision
    closed = bool(decision) and close_loop(decision, req.text)
    if closed:
        sess.log.append(Event(type=EventType.REPRODUCTION, learner_id=learner_id, timestamp=_now(),
                              payload={"target_form": req.target_form}))
        msg = f"Modified-output loop closed — you re-produced «{req.target_form or 'the form'}». ✓"
    else:
        msg = f"Not yet — include the corrected form «{req.target_form or ''}» and try again."
    return S.ReproduceResponse(closed=closed, message=msg)


@_synchronized
def dashboard(learner_id: str) -> S.DashboardResponse:
    sess = STORE.get(learner_id)
    return build_dashboard(sess.model, CURRICULUM)


# --------------------------------------------------------------------------- #
# Speech layer (SL-5): record -> analyze -> deferred grounded feedback -> re-record
# --------------------------------------------------------------------------- #

class ConsentRequired(Exception):
    """Raised when voice analysis is attempted without recording consent (privacy)."""


def _decode_wav(wav_base64: str) -> str:
    try:
        raw = base64.b64decode(wav_base64, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("invalid base64 audio")
    if len(raw) < 44 or raw[:4] != b"RIFF":
        raise ValueError("not a WAV file")
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="speech_")
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
    return path


@_synchronized
def speech_consent(learner_id: str, req) -> dict:
    sess = STORE.get(learner_id)
    is_minor = bool(req.is_minor)
    # Minors can never opt into retention/training of biometric audio (COPPA/GDPR-K).
    allow_training = bool(req.allow_training) and not is_minor
    sess.consent = {"consented": bool(req.consented), "allow_training": allow_training, "is_minor": is_minor}
    sess.log.append(Event(type=EventType.CONSENT_GIVEN, learner_id=learner_id, timestamp=_now(),
                          payload={"consented": sess.consent["consented"],
                                   "allow_training": allow_training, "is_minor": is_minor}))
    return {"ok": True, "consented": sess.consent["consented"], "allow_training": allow_training}


def _target_text_for(sess: "LearnerSession", req) -> Optional[str]:
    if req.target_text:
        return req.target_text
    if req.item_id and req.item_id in sess.items and sess.items[req.item_id].expected:
        return sess.items[req.item_id].expected[0]
    return None


def _update_phon_kc(sess: "LearnerSession", kc_id: str, correct: bool, now) -> Optional[Event]:
    params = CURRICULUM.kcs[kc_id].default_bkt if kc_id in CURRICULUM.kcs else None
    st = sess.model.ensure_bkt(kc_id, params)
    pre_mastered = st.mastered
    new_st, _tele = _update_bkt(st, correct)
    sess.model.bkt[kc_id] = new_st
    card = sess.model.ensure_card(kc_id)
    sess.model.cards[kc_id] = _fsrs_review(card, _fsrs_rating(correct, None, None), now)
    if (not pre_mastered) and new_st.mastered:
        return Event(type=EventType.MASTERY_ADVANCE, learner_id=sess.learner_id, timestamp=now,
                     payload={"kc_id": kc_id, "post_mastery": new_st.p_mastery, "via": "speech"})
    return None


def _speech_error(analysis) -> Tuple[Optional[dict], str]:
    """The SINGLE highest-priority issue (prosody-first), grounded in the verified
    transcript + acoustic evidence — never asserting beyond what was measured."""
    snippet = (analysis.transcript or "").strip()
    said = f" You said: «{snippet}»." if snippet else ""
    if analysis.prosody.is_monotone:
        msg = (f"Your intonation stayed quite flat (pitch range "
               f"{analysis.prosody.f0_range_semitones:.1f} semitones). Let your pitch rise and fall more.{said}")
        return ({"category": "pronunciation", "error_type": "prosody", "is_target_form": False,
                 "target_form": None, "correction": None, "acceptable": False, "dialectal": False,
                 "impairs_intelligibility": True, "rule_id": None, "description": "flat intonation"}, msg)
    # Segmental contrast feedback requires real phoneme-level evidence (the open
    # scorer is gated off in Stage 1), so it only fires behind _PHONEME_ENABLED.
    # Until then, prosody (a real F0 measurement) is the only segmental-grade signal
    # surfaced — which is the intended prosody-first behaviour (resolves SPEECH-4).
    pron = analysis.pronunciation
    if _PHONEME_ENABLED and pron:
        cands = [c for c in pron.contrast_outcomes
                 if c.score < 0.6 and not c.dialect_variant_accepted and c.confidence >= _SPEECH_CONF_FLOOR]
        cands.sort(key=lambda c: (c.functional_load != "high", c.score))
        if cands:
            c = cands[0]
            kc = CURRICULUM.kcs.get(c.kc_id)
            label = kc.label if kc else c.kc_id
            msg = f"Focus on the contrast {label} — it changes meaning in Spanish.{said}"
            return ({"category": "pronunciation", "error_type": "segmental", "is_target_form": True,
                     "target_form": label, "correction": label, "acceptable": False, "dialectal": False,
                     "impairs_intelligibility": c.functional_load == "high", "rule_id": None,
                     "description": f"contrast {label}"}, msg)
    return (None, "Clear and natural — your message came across well.")


def speech_record(learner_id: str, req) -> S.SpeechFeedbackResponse:
    # NOT @_synchronized: the slow (~500ms) subprocess analysis runs LOCK-FREE so it
    # cannot stall every other session op; only the sub-millisecond state mutation is
    # serialized under _STORE_LOCK.
    sess = STORE.get(learner_id)
    if not (sess.consent and sess.consent.get("consented")):
        raise ConsentRequired("voice-recording consent required before analysis")
    now = _now()
    wav_path = _decode_wav(req.wav_base64)
    target_text = _target_text_for(sess, req)
    # Audited retention decision (fail-closed in Stage 1: no managed store exists).
    consent_rec = _ConsentRecord(
        learner_id=learner_id, consented=bool(sess.consent.get("consented")),
        allow_training=bool(sess.consent.get("allow_training")), is_minor=bool(sess.consent.get("is_minor")))
    would_store = _should_store_audio(_RETENTION, consent_rec)  # always False in Stage 1
    # ---- slow work, LOCK-FREE: subprocess analysis + raw-audio discard ----
    try:
        analysis = analyze_recording(wav_path, target_text=target_text, dialect=req.dialect,
                                     enable_phoneme=_PHONEME_ENABLED)
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)  # ALWAYS discard the raw WAV (features-not-audio; VP-1/SEC-001)
    analysis.artifact.raw_discarded = True
    analysis.artifact.path = None
    fm = to_fluency_metrics(analysis)  # pure
    error, grounded = _speech_error(analysis) if analysis.reliable else (None, "")  # pure

    # ---- state mutation, UNDER LOCK (sub-millisecond) ----
    with _STORE_LOCK:
        sess.log.append(Event(type=EventType.AUDIO_DISCARDED, learner_id=learner_id, timestamp=now,
                              payload={"reason": "features-not-audio default", "would_store": would_store}))
        sess.log.append(Event(type=EventType.RECORDING_CAPTURED, learner_id=learner_id, timestamp=now,
                              payload={"duration_s": analysis.artifact.duration_s}))
        events: List[str] = ["recording_captured"]

        sess.model.fluency = update_running_fluency(sess.model.fluency, fm)
        acc_now = sess.model.rolling_accuracy.mean() or 0.0
        sess.model.articulation_rate_history.append(fm.articulation_rate)
        sess.model.fluency_accuracy_pairs.append([fm.articulation_rate, acc_now])
        if len(sess.model.articulation_rate_history) > _HIST_CAP:
            sess.model.articulation_rate_history = sess.model.articulation_rate_history[-_HIST_CAP:]
            sess.model.fluency_accuracy_pairs = sess.model.fluency_accuracy_pairs[-_HIST_CAP:]
        sess.model.learning_minutes += max(0.2, analysis.artifact.duration_s / 60.0)
        sess.log.append(Event(type=EventType.SPEECH_ANALYZED, learner_id=learner_id, timestamp=now, payload={
            "articulation_rate": fm.articulation_rate, "mid_clause_pause_ratio": fm.mid_clause_pause_ratio,
            "utterance_score": analysis.pronunciation.utterance_score if analysis.pronunciation else None,
            "reliable": analysis.reliable}))
        events.append("speech_analyzed")
        if analysis.reliable:
            # MEASUREMENT for the Goodhart/eval harness (SPEECH-NO-MEASUREMENT-EVENT).
            sess.log.append(Event(type=EventType.MEASUREMENT, learner_id=learner_id, timestamp=now, payload={
                "ei": acc_now, "c_test": sess.model.rolling_comprehension.mean() or 0.0,
                "fluency": fm.articulation_rate, "source": "speech"}))

        # Phonological-contrast KC mastery is written ONLY with real phoneme evidence
        # (behind _PHONEME_ENABLED). Stage-1 placeholder scores never advance mastery
        # (resolves SPEECH-KC-ALWAYS-CORRECT / SPEECH-1).
        kc_updates: List[str] = []
        if _PHONEME_ENABLED and analysis.reliable and analysis.pronunciation:
            for co in analysis.pronunciation.contrast_outcomes:
                if co.kc_id in CURRICULUM.kcs and co.confidence >= _SPEECH_CONF_FLOOR \
                        and not co.dialect_variant_accepted:
                    ev = _update_phon_kc(sess, co.kc_id, co.score >= 0.6, now)
                    kc_updates.append(co.kc_id)
                    if ev is not None:
                        sess.log.append(ev); events.append("mastery_advance")

        debrief_view = None
        degraded = not analysis.reliable
        if degraded:
            sess.log.append(Event(type=EventType.FEEDBACK_DEGRADED, learner_id=learner_id, timestamp=now,
                                  payload={"asr_confidence": analysis.asr_confidence, "notes": analysis.notes}))
            events.append("feedback_degraded")
        elif error is not None:
            level = sess.model.placement.estimated_cefr if sess.model.placement else CEFRLevel.A1
            decision = decide_feedback(error, phase="free", unit_target_form=error.get("target_form"),
                                       is_slip=False, learner_level=level)
            if decision.cf_type.value != "none":
                debrief_view = S.FeedbackView(
                    cf_type=decision.cf_type.value, timing=decision.timing.value, message=grounded,
                    requires_reproduction=decision.requires_reproduction,
                    reproduction_prompt=decision.reproduction_prompt, target_form=decision.target_form)
                sess.log.append(Event(type=EventType.CF_DELIVERED, learner_id=learner_id, timestamp=now,
                                      payload={"cf_type": decision.cf_type.value, "modality": "speech"}))

        token = f"sp{len(sess.log.events)}"
        sess.speech_prior = {"token": token, "target_text": target_text, "dialect": req.dialect,
                             "articulation_rate": fm.articulation_rate,
                             "mid_clause_pause_ratio": fm.mid_clause_pause_ratio}

    return S.SpeechFeedbackResponse(
        reliable=analysis.reliable, degraded=degraded, transcript=analysis.transcript,
        fluency=_fluency_view(fm), prosody=_prosody_view(analysis.prosody),
        pronunciation=_pron_view(analysis.pronunciation), debrief=debrief_view,
        kc_updates=kc_updates, events=events, rerecord_token=token)


def speech_rerecord(learner_id: str, req) -> S.SpeechRerecordResponse:
    # NOT @_synchronized: subprocess analysis runs lock-free (see speech_record).
    sess = STORE.get(learner_id)
    prior = sess.speech_prior
    if not prior or prior.get("token") != req.rerecord_token:
        raise KeyError("no matching recording to re-record against")
    if not (sess.consent and sess.consent.get("consented")):
        raise ConsentRequired("voice-recording consent required")
    now = _now()
    wav_path = _decode_wav(req.wav_base64)
    target_text = req.target_text or prior.get("target_text")
    try:
        analysis = analyze_recording(wav_path, target_text=target_text,
                                     dialect=prior.get("dialect", "latam_general"), enable_phoneme=_PHONEME_ENABLED)
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)
    fm = to_fluency_metrics(analysis)
    a_before, a_after = prior["articulation_rate"], fm.articulation_rate
    m_before, m_after = prior["mid_clause_pause_ratio"], fm.mid_clause_pause_ratio
    # Require a GENUINE net gain on at least one dimension (meaningful epsilon), not
    # mere non-regression (resolves SPEECH-RERECORD-IMPROVED-OR).
    _RATE_EPS, _PAUSE_EPS = 0.10, 0.03
    improved = (a_after >= a_before + _RATE_EPS) or (m_after <= m_before - _PAUSE_EPS)
    with _STORE_LOCK:
        # Re-check the token under the lock (it may have been consumed concurrently).
        if sess.speech_prior is None or sess.speech_prior.get("token") != req.rerecord_token:
            raise KeyError("no matching recording to re-record against")
        sess.log.append(Event(type=EventType.AUDIO_DISCARDED, learner_id=learner_id, timestamp=now,
                              payload={"reason": "features-not-audio default", "phase": "rerecord"}))
        sess.model.fluency = update_running_fluency(sess.model.fluency, fm)
        sess.log.append(Event(type=EventType.RERECORD, learner_id=learner_id, timestamp=now, payload={
            "articulation_rate_before": a_before, "articulation_rate_after": a_after, "improved": improved}))
        # Invalidate the token so it cannot be replayed (SPEECH-RERECORD-TOKEN-REPLAY).
        sess.speech_prior = None
    return S.SpeechRerecordResponse(
        closed=True, improved=improved,
        message="Nice — that flowed better." if improved else "Keep practicing that one; try again when ready.",
        articulation_rate_before=round(a_before, 3), articulation_rate_after=round(a_after, 3),
        mid_clause_pause_before=round(m_before, 3), mid_clause_pause_after=round(m_after, 3))


def phoneme_gate() -> S.PhonemeGateResponse:
    return S.PhonemeGateResponse(
        unlocked=False,
        reasons=["No Spanish human-rater benchmark yet (speechocean762 is English-only).",
                 "Requires phoneme PCC >= 0.6, utterance PCC >= 0.7, dialect false-positive rate near 0.",
                 "Word/utterance-level intelligibility feedback is active; phoneme-level is Stage 2."],
        thresholds=_PHONEME_GATE)


def _fluency_view(fm) -> S.FluencyView:
    return S.FluencyView(
        articulation_rate=fm.articulation_rate, mean_length_of_run=fm.mean_length_of_run,
        mid_clause_pause_ratio=fm.mid_clause_pause_ratio, silent_pause_ratio=fm.silent_pause_ratio,
        filled_pause_ratio=fm.filled_pause_ratio, repair_rate=fm.repair_rate)


def _prosody_view(p) -> S.ProsodyView:
    return S.ProsodyView(
        f0_mean_hz=p.f0_mean_hz, f0_range_semitones=p.f0_range_semitones, is_monotone=p.is_monotone,
        contour_times_s=p.contour_times_s, contour_f0_hz=p.contour_f0_hz,
        stress_mark_times_s=p.stress_mark_times_s)


def _pron_view(pron) -> Optional[S.PronunciationView]:
    if pron is None:
        return None
    return S.PronunciationView(
        utterance_score=pron.utterance_score, prosody_score=pron.prosody_score, word_scores=pron.word_scores,
        contrast_outcomes=[S.ContrastOutcomeView(
            kc_id=c.kc_id, score=c.score, functional_load=c.functional_load,
            dialect_variant_accepted=c.dialect_variant_accepted, confidence=c.confidence)
            for c in pron.contrast_outcomes],
        phoneme_available=bool(pron.phoneme_scores is not None))
