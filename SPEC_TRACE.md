# Spec → module traceability (Stage 1 slice)

Every in-scope `-> BUILD` directive maps to code and a test. Methodology sections
are cited by number; adaptive-layer sections by letter (A–E). "✓ test" names the
file that exercises it.

## Methodology spec (rev.3) — pedagogy

| § | Directive (abbrev) | Module(s) | Test |
|---|---|---|---|
| 0.1 | Utterance-fluency metrics as primary speaking KPI (artic. rate, run length, mid-clause/silent/filled pauses, repair) | `app/production/fluency.py`; `LearnerModelState.fluency` | `test_production_fluency.py` |
| 0.3 | EI + C-test placement, fresh items, feeds learner model | `app/onboarding/placement.py` | `test_api_e2e.py`, `e2e_flow.py` |
| 0.4 | Needs analysis → dialect/domain/formality + Ideal L2 Self seed | `app/onboarding/needs.py` | `test_api_e2e.py` |
| 0.5 | Anti-gaming: triangulate, no single proxy gates; divergence flagged | `LearnerModelState` triangulation; `app/eval/detectors.divergence`; `app/onboarding/dashboard.py` | `test_eval_harness.py` |
| 1.1 | Comprehensible-input library at 95–98% coverage; input hours tracked | `app/content/*`; curriculum RWL items; `input_minutes` | `test_content_validator.py` |
| 1.2 | Daily spontaneous production (non-negotiable) | `app/production/tasks.py`; `/api/production/*` | `test_api_e2e.py` |
| 1.4 | Task-complexity + CAF trade-off + pre-task planning dial | `app/production/tasks.build_task` (fluency=no-plan+time-pressure; accuracy/complexity=planning) | `test_production_*` |
| 1.6 | Skill-specificity: train target skill in its modality | `Item.skill/direction`; policy serves productive for active use | `test_engine_policy.py` |
| 1.7 | Timed production / automatization | verb-form `time_limit_s=5`; `rating_from_outcome` | `test_engine_fsrs.py` |
| 1.8 | Chunks/collocations as units | KCType.CHUNK; `_CHUNKS` | `test_contracts.py` |
| 2.1 | FSRS scheduling at ~90% retention over words/chunks/verb-forms/constructions | `app/engine/fsrs.py`; `FSRSParameters.request_retention=0.90` | `test_engine_fsrs.py` |
| 2.2 | Production-based retrieval default; receptive scaffold on first exposure only | `app/engine/policy._new_material` | `test_engine_policy.py` |
| 2.3 | Productive-direction default; receptive only for comprehension/scaffold | `Item.direction` validator; `policy._new_material` (productive pool) | `test_contracts.py`, `test_engine_policy.py` |
| 2.4 | Frequency-ordered vocab; coverage % dashboard | `app/data/frequency_es.py`; `dashboard.coverage_pct` | `test_contracts.py` |
| 2.6 | High-freq verb FORMS as SRS items; cloze-in-context + timed | KCType.VERB_FORM; verb-form items | `test_contracts.py` |
| 2.9 | Constructions as productive cloze/transformation (no MCQ) | construction items (CLOZE/TRANSFORMATION) | `test_contracts.py` |
| 2.10 | Image meaning for concrete vocab; L1 gloss only abstract | `Cue`; curriculum cue selection | `test_contracts.py::test_concrete_lexemes_prefer_image_cue` |
| 3.1 | Honest hours-to-milestone roadmap | `constants.FSI_MILESTONES_HOURS`; dashboard | `e2e_flow.py` |
| 3.3 | Phonological contrasts via HVPT minimal pairs | KCType.PHONOLOGICAL_CONTRAST; MINIMAL_PAIR items | `test_contracts.py` |
| 3.5 | Grammar sequence (ser/estar→pret→imp→contrast→por/para→subj) | `app/data/curriculum.build_prereq_graph` | `test_contracts.py::test_prereq_graph_*` |
| 4.2 | Pronunciation intelligibility-not-nativeness; ASR non-gating | `feedback.decide_feedback` pronunciation gate | `test_production_feedback.py` |
| 4.5 | CF policy: recast/prompt by type, deferred timing, one correction, modified-output loop | `app/production/feedback.py` | `test_production_feedback.py` |
| 4.6 | Controlled→free; production-onset fork | `NeedsProfile.production_onset`; controlled vs free phase | `test_production_feedback.py` |
| 6.2 | Ideal L2 Self seeded + surfaced | `needs.ideal_l2_self`; dashboard distal goal | `test_api_e2e.py` |
| 6.7 | Honest dashboard: can-do + CEFR + fluency + hours + proximal/distal | `app/onboarding/dashboard.py`; `app/web` | `test_api_e2e.py`, `e2e_flow.py` |
| 7.1 | Functional/can-do syllabus | KCType.CAN_DO_FUNCTION | `test_contracts.py` |
| 7.3 | LLM input behind frequency allowlist + post-gen coverage check + regen | `app/content/validator.py` | `test_content_validator.py`, `test_content_redteam.py` |
| 7.7 | Verify comprehension (not play-time) | `app/content/comprehension.py`; COMPREHENSION_CHECK | `test_content_validator.py` |
| 8.3 | Avoid recognition-tap/MCQ/persistent L1 overlay | no MCQ item types; `Cue.is_l1` discipline; SPA renders gloss tap-style not overlay | `test_contracts.py` |

## Adaptive-learning-layer best-practices — mechanism

| § | Directive | Module(s) | Test |
|---|---|---|---|
| A | KC schema + Q-matrix (lexeme/construction/can-do/phonological) + acyclic prereq graph | `app/contracts/kc.py`; `app/data/curriculum.py` | `test_contracts.py` |
| A | BKT per KC, guess<0.3 / slip<0.1, mastery P≥0.95 | `app/engine/bkt.py`; `BKTParams` guards | `test_engine_bkt.py` |
| A | Elo joint ability/difficulty cold-start | `app/engine/elo.py` | `test_engine_elo.py` |
| A | FSRS family for *when* | `app/engine/fsrs.py` | `test_engine_fsrs.py` |
| B | Mastery threshold 0.95; gentle-slope task selection | `policy._new_material` | `test_engine_policy.py` |
| B | Target success ≈ 85% for new material | `policy` + `predicted_success`; `constants.TARGET_SUCCESS_RATE` | `test_engine_simulation.py` |
| B | Prerequisite-graph constraint (outer fringe / ready-to-learn) | `PrerequisiteGraph.outer_fringe`; policy | `test_engine_policy.py`, `test_contracts.py` |
| B | DDA: cap step-to-step difficulty change | `policy` `difficulty_step_cap` + `last_served_difficulty` | `test_engine_policy.py` |
| C | Error vs slip (miss on mastered = slip, not re-teach) | `update_bkt` `was_slip`; `policy._slip_reprompt` | `test_engine_bkt.py` |
| C | CF type & timing | `app/production/feedback.py` | `test_production_feedback.py` |
| C | Wheel-spinning (~8–10), gaming, carelessness detectors | `app/eval/detectors.py`; `WHEEL_SPIN_THRESHOLD=9` | `test_eval_harness.py` |
| D | North-star = delayed/transfer gain, not engagement; A/B + Goodhart guard | `app/eval/harness.py` (replay, ABTest) | `test_eval_harness.py` |
| D | Open Learner Model w/ limited learner control | `app/onboarding/dashboard.py`; `app/web` OLM panels | `test_api_e2e.py` |
| D | Subgroup fairness (ABROCA) | `app/eval/fairness.py` | `test_eval_harness.py` |
| D/E | LLM behind guards: validate before serving; difficulty from measurement model, not LLM | `app/content/validator.py`; `Item.is_servable`; `Item.elo_difficulty` set by engine | `test_content_redteam.py` |
| E | Cold-start: population priors + short adaptive placement | `BKTParams` defaults; `placement` → Elo seed | `test_api_e2e.py` |
| E | Inner/outer loop split | outer=`policy.select_next`; inner=`update_after_attempt`+`feedback` | `test_engine_*`, `test_production_*` |

## Deviations from spec (justified)

1. **Implementation language: Python, not a JS/TS web stack.** The environment had no
   Node/Homebrew (only Python 3.9 + pip + git). Python is equally able to satisfy every
   directive (it is the natural language for the BKT/Elo/FSRS engine) and the frontend is
   build-free vanilla JS, browser-loadable with zero bundler. No pedagogy/mechanism
   directive is affected.
2. **LLM provider is deterministic by default (no live key).** No `ANTHROPIC_API_KEY` was
   available. Per adaptive-layer D/E, the *validator/guard* is the load-bearing, tested
   component ("no unvalidated LLM content reaches a learner; difficulty set by the
   measurement model, never LLM self-rating"). The content pipeline runs a deterministic
   in-band provider behind the guard plus a wired (inactive) `AnthropicProvider`, and the
   guard is red-teamed. This satisfies the directive without a live key.
3. **Real E2E run driven over live HTTP, not via in-browser clicks.** All three browser
   channels were unavailable in this environment (Preview MCP sandbox cannot read the
   project to host the Python server; no Chrome extension connected; computer-use access
   request timed out). The real end-to-end run therefore drove the exact endpoints the SPA
   calls over the live TCP server (`scripts/e2e_flow.py` → `runs/e2e_trace.md`), exercising
   onboarding→placement→practice→production→reproduction→dashboard with guardrail asserts.
   This validates the deployed path; it is not a defect in the app.

## Known gaps (next slice)

- **Input-as-a-channel scheduling.** The comprehensible-input items (reading-while-listening,
  extensive reading) and validator/comprehension checks are built and tested, but the
  Stage-1 practice loop schedules retrieval practice (productive-direction default, 2.3),
  so input items (which share KCs with lexemes) aren't surfaced in a pure practice burst —
  `input_hours` reads 0 until input is scheduled as its own channel. This is the clearest
  Stage-2 wiring task.
- **CF target-form prompts** downgrade to a clarification request unless the target maps to a
  curated grammar rule (anti-hallucination conservatism). Expanding the curated rule table /
  passing rule tags from the unit layer would let more target forms get an output-pushing prompt.
- ASR/audio is represented by text transcripts standing in for speech (fluency annotation is
  synthesized from text); real audio + forced alignment is Stage 2 (pronunciation HVPT).

## Battle-testing & optimization (QA pass)

Beyond the adversarial review, a stress/robustness/performance pass ([tests/test_stress.py](tests/test_stress.py),
[scripts/stress_load.py](scripts/stress_load.py)) found and fixed three real issues:

1. **Correctness — prerequisite bypass via multi-KC items (caught by long-run invariant fuzzing).**
   A can-do KC could reach mastery before its prerequisites because a multi-KC item served for a
   different (prereq-satisfied) KC advanced *all* its KCs. Fixed by gating the BKT/FSRS/can-do write
   path on prerequisite satisfaction (`update_after_attempt`): a co-KC is only advanced once its own
   prerequisites are mastered. Verified: 4000-step perfect learner and noisy learners show **zero
   prerequisite violations**; simulation still converges into [0.70, 0.95].
2. **Concurrency — data races in the in-memory store.** FastAPI runs the sync endpoints in a
   threadpool; the shared `SessionStore` (`_counter`, per-learner dict mutation) raced under load.
   Fixed with a global re-entrant lock serializing all state mutations. Verified: **120 concurrent
   learners, 10,200 requests, 0 id collisions, 0 cross-learner contamination, 0 5xx**.
3. **Performance — 8× faster onboarding.** `STORE.create` deep-copied all 201 Pydantic items per
   learner (~3.7ms). The engine only mutates the scalar `elo_difficulty`, so a shallow copy is
   sufficient and isolated — **3.69ms → 0.43ms**. Also bounded the per-learner fluency history lists
   to a recent window (no unbounded memory in long-lived sessions).

Latency under 120-thread load: p50 20ms / p95 28ms / 1543 req/s (the p50 is global-lock serialization
under synthetic hammering, far above human-paced use). **Remaining production notes** (not bugs):
per-learner locks would raise concurrent throughput; the in-memory event log would be persisted +
truncated in production (it is the harness audit trail, kept whole in the slice).

---

# Speech layer (Stage 1) → module map

The speech layer extends (does not duplicate) the existing app. The GPL deterministic
core lives in a **separate, process-isolated `speech/` package**; the app reaches it only
via `subprocess` (`speech.cli`). Licenses: [LICENSES_SPEECH.md](LICENSES_SPEECH.md).

| Spec § (speech) / methodology | Directive | Module(s) | Test |
|---|---|---|---|
| §1 capture | getUserMedia/MediaRecorder/AudioWorklet @16kHz mono, push-to-talk, hi-fi mode, optional Silero VAD | `app/web/recorder.js`; `app/web/speech.css` | (browser; fixture-driven `scripts/speech_e2e.py`) |
| §1 contracts | audio-artifact + recording-event schema integrated w/ existing event/attempt schema | `app/contracts/audio.py`; new `EventType.*` (RECORDING_CAPTURED, SPEECH_ANALYZED, RERECORD, AUDIO_DISCARDED, FEEDBACK_DEGRADED, CONSENT_GIVEN, PHONEME_GATE_BLOCKED) | `test_speech_contracts.py` |
| §2 ASR | transcript + word alignment + confidence; scripted (target-text) provider; optional gated faster-whisper; never a hard gate | `speech/asr.py` | `test_speech_asr.py` |
| §4 / 0.1 fluency | de Jong & Wempe syllable-nuclei on Parselmouth → speech/articulation rate, silent pauses, runs, F0 contour | `speech/fluency.py` (GPL-isolated) | `test_speech_fluency.py` |
| §4 / 0.1 pause location | mid- vs end-clause pause labelling; filled-pause + repair detection | `speech/clauses.py` (rule-based; spaCy-es drop-in) | `test_speech_fluency.py` |
| §3 / 4.2 pronunciation | word/utterance intelligibility-calibrated; multi-dialect (seseo/distinción, yeísmo, /s/-aspiration) accepted; functional-load weighting; prosody-first | `speech/pronunciation.py` | `test_speech_pron.py` |
| §3 phoneme (Stage 2) | wav2vec2-xlsr-espeak → GOP → GOPT/E2E-R; OFF behind feature flag + benchmark gate | `speech/pronunciation.score_phonemes_gop` (scaffold); `session.phoneme_gate` | `test_speech_eval.py`, `test_speech_e2e.py` |
| §5 / 4.5 feedback | route real scores through the EXISTING deterministic CF gate: one item, deferred-to-debrief, prosody-first, recasts/prompts; grounded wording; degrade to encouragement + re-record on low confidence | `app/api/session.speech_record` + `app/production/feedback.py` | `test_speech_e2e.py` |
| §5 modified-output | re-record + compare (closes the loop) | `app/api/session.speech_rerecord` | `test_speech_e2e.py` |
| §5 / adaptive phon-KC | confidence-gated per-KC outcomes → existing BKT/Elo + FSRS PHONOLOGICAL_CONTRAST KCs | `app/api/session._update_phon_kc`; 4 new phon KCs in `app/data/curriculum.py` | `test_speech_e2e.py` |
| §6 privacy | consent; features-not-audio default (raw discarded); retention/minors; GDPR Art.9 note | `speech/privacy.py`; `app/api/session.speech_*` (unlink + AUDIO_DISCARDED) | `test_speech_eval.py`, `test_speech_e2e.py` |
| §6 eval / gate | PCC/Spearman/MSE; dialect false-positive rate; BenchmarkGate blocks phoneme scores until thresholds | `speech/eval.py` | `test_speech_eval.py` |
| §6 GPL isolation | de Jong/Parselmouth in a separate process; app never links GPL | `speech/cli.py` (boundary); `app/speech_adapter.py` (subprocess) | verified: `app.speech_adapter` does not import parselmouth |

## Speech-layer deviations (justified)
1. **spaCy-es replaced by a rule-based clause segmenter** — spaCy will not build on this Python 3.9/platform
   (no wheel; build fails). `speech/clauses.py` uses a deterministic conjunction/punctuation segmenter for
   mid- vs end-clause pause location; spaCy-es is a drop-in upgrade behind the same interface. No spec
   directive is unmet (pause location is computed and tested).
2. **faster-whisper / large-v3 not downloaded (~3GB, no GPU)** — the **scripted provider** (target-text
   constrained, the correct approach for read-aloud/shadowing per §2) is the active path; the faster-whisper
   adapter is wired, MIT, and lazy/gated by `SPEECH_ASR_MODEL`. ASR is never a hard gate.
3. **Commercial pronunciation oracle inactive (no API key)** — `OracleAdapter` is key-gated and off; the
   deterministic intelligibility-calibrated word/utterance scorer is the active path; phoneme scores stay OFF
   behind the feature flag + benchmark gate regardless (Stage 2).
4. **Real-mic browser E2E not run (no connected browser/mic)** — the real-audio pipeline was validated
   end-to-end over live HTTP with **WAV fixtures** (`scripts/speech_e2e.py`), which §6 / the goal explicitly
   permits where no live mic is available. The capture UI (`recorder.js`) is written and served but not mic-tested here.
5. **Synthetic WAV fixtures** stand in for real L2-Spanish recordings (none available without recordings); they
   verify the deterministic measurement plumbing (exact syllable/pause counts), NOT absolute pronunciation
   quality — which requires the Stage-2 Spanish human-rater benchmark (the gate that unlocks phoneme scores).

## Speech-layer adversarial review (all 15 findings fixed)

A 20-agent find→verify review over safety, license, security, privacy, and correctness confirmed 15 issues, all fixed:
- **Critical/high — privacy retention.** The opt-in path left the raw WAV in the OS temp dir (unencrypted, no retention).
  Fixed: raw audio is now ALWAYS discarded (fail-closed via the audited `speech.privacy.should_store_audio` with a
  Stage-1 `RetentionPolicy(store_raw_audio=False)`); minors can never opt into training; consent audit records
  `allow_training`; re-record also logs `AUDIO_DISCARDED`; the client collects `is_minor`/`allow_training`.
- **Medium — correctness.** Phonological-contrast KC mastery was advancing on every recording from placeholder
  pronunciation scores (no real phoneme evidence ⇒ always "correct"). Fixed: KC mastery writes are gated behind the
  phoneme benchmark (`_PHONEME_ENABLED`), so Stage 1 surfaces contrast feedback but writes NO mastery without evidence.
  The speech path now emits a `MEASUREMENT` event for the Goodhart harness; the re-record token is single-use; the
  `improved` signal requires a genuine net gain.
- License/security dimensions: confirmed openSMILE absent, GPL confined to the subprocess (`app/` never imports
  parselmouth), subprocess args passed as a list (no shell injection), audio bounds + temp-file cleanup enforced.
+5 regression tests lock the critical fixes. See `tests/test_speech_e2e.py`.

## Speech-layer battle-testing (concurrency + fuzzing)

A stress pass on the audio path ([tests/test_speech_stress.py](tests/test_speech_stress.py)) found and fixed a real
concurrency defect and hardened robustness:
- **Concurrency — global lock held during the subprocess (fixed).** `speech_record`/`speech_rerecord` were
  `@_synchronized`, so the ~500ms GPL subprocess analysis held the global store lock, stalling *every* other session
  op. Measured: a dashboard read during a speech analysis took **255ms**; 8 concurrent records took **2123ms**
  (serialized). Fixed by running the subprocess analysis **lock-free** and holding `_STORE_LOCK` only for the
  sub-millisecond state mutation. After: dashboard-during-analysis **2.1ms**, 8 concurrent records **850ms** (parallel,
  CPU-bound). A deterministic regression test asserts (from a separate thread) the lock is not held during analysis.
- **Edge-case fuzzing — degrade, never 500.** Corrupt/unparseable WAV (RIFF + garbage), pure silence, sub-0.3s,
  fully-clipped, stereo, odd sample rate, and non-finite samples all return a well-formed degraded response; non-WAV
  and empty payloads → 400; oversize → 422. Concurrent records stay isolated (one `SPEECH_ANALYZED` per learner).
- **Remaining perf note** (not a bug): subprocess startup (~300ms, Python + parselmouth import) per request is inherent
  to GPL-isolation-by-subprocess; a long-running speech service (FastAPI on a second port) would amortize it — a clean
  Stage-2 optimization since feedback is deferred (batch processing is acceptable).

## Speech-layer known gaps (Stage 2)
- The open Spanish **phoneme GOP scorer** (wav2vec2-xlsr-53-espeak-cv-ft → GOP → GOPT/E2E-R head) is scaffolded
  but not built; user-facing phoneme scores stay gated until a **Spanish human-rater benchmark** reaches
  phoneme PCC ≥ 0.6 / utterance ≥ 0.7 with near-zero dialect false positives.
- Richer pitch-contour visuals (native-model overlay, per-phoneme colour) and acoustic disfluency detection.
- On-device whisper.cpp + Silero ONNX for an offline/private mode.
