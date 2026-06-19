# Architecture — Fluency-First Spanish (Stage 1 vertical slice)

This document describes how the build realizes the two source-of-truth specs and
where each `-> BUILD` directive lives. The line-by-line directive→module map is in
[SPEC_TRACE.md](SPEC_TRACE.md).

## The two specs and how they compose

- **Methodology spec (rev.3)** — the *what/why of learning* (pedagogy). Wins on pedagogy conflicts.
- **Adaptive-learning-layer best-practices** — the *how of personalization* (the modeling/sequencing
  mechanism). Wins on modeling/sequencing-mechanism conflicts.

The methodology defines the targets (fluency operationalized via utterance metrics; production-direction
retrieval; comprehensible input at 95–98% coverage; corrective-feedback type/timing; honest, gaming-resistant
progress). The adaptive layer defines the engine that hits those targets (Elo cold-start, per-KC BKT mastery,
FSRS spacing, an 85%-success sequencing policy under a prerequisite graph, with the LLM strictly behind a
deterministic policy + validation layer).

## Layered design (ITS architecture; adaptive-layer E)

```
                ┌─────────────────────────────────────────────────────────────┐
   Frontend     │  app/web  — build-free SPA: onboarding → placement →         │
   (browser)    │  session → production → dashboard/OLM                        │
                └───────────────┬─────────────────────────────────────────────┘
                                │ REST (app/api/schemas.py views)
                ┌───────────────▼─────────────────────────────────────────────┐
   API / orch.  │  app/api/main.py + session.py  — request handling, in-memory │
                │  learner store, wiring. NO pedagogy logic of its own.        │
                └───┬───────────┬───────────────┬───────────────┬─────────────┘
                    │           │               │               │
       ┌────────────▼──┐  ┌─────▼──────┐  ┌─────▼───────┐  ┌─────▼──────────┐
   WS-B│ engine        │  │WS-C content│  │WS-D production│  │WS-F eval       │
       │ elo/bkt/fsrs/ │  │ llm/gen/   │  │ tasks/fluency/│  │ harness/       │
       │ policy (OUTER │  │ validator/ │  │ feedback (CF) │  │ detectors/     │
       │ + write path) │  │ compre-    │  │               │  │ fairness       │
       │               │  │ hension    │  │               │  │ (Goodhart)     │
       └───────┬───────┘  └─────┬──────┘  └──────┬────────┘  └──────┬─────────┘
               │                │                │                  │
               └────────────────┴────────┬───────┴──────────────────┘
                                          │ imports only
                            ┌─────────────▼───────────────────────────┐
                       WS-A │ app/contracts (types) + app/data         │
                            │ (frequency corpus + 70-KC/201-item       │
                            │ curriculum, acyclic prereq graph)        │
                            └──────────────────────────────────────────┘
```

### Inner loop vs outer loop (VanLehn 2006; adaptive-layer E)
- **Outer loop** (which task next): `app/engine/policy.py` — selects the next item to hold rolling
  new-material success ≈ 85% (Wilson 85% Rule) under prerequisite-graph constraints (outer fringe /
  Knowledge Space Theory), letting FSRS govern reviews. Deterministic; never the LLM.
- **Inner loop** (within-task feedback + model update): `app/engine` write path updates BKT/FSRS/Elo per
  attempt; `app/production/feedback.py` chooses corrective-feedback type/timing and closes the modified-output
  loop. This is where the largest, most consistent ITS gains live (VanLehn d≈0.76 step-based).

## The learner model (single source of truth)

`app/contracts/learner.py::LearnerModelState` triangulates **four independent competence signals**
(accuracy, fluency, comprehension, functional can-do) *precisely so no single proxy can gate progress*
(methodology 0.5; adaptive-layer B/D). It holds: needs profile, placement, Elo ability, per-KC BKT state,
per-KC FSRS cards, utterance-fluency metrics, can-do statuses, input/learning minutes, and rolling windows.

## Knowledge representation (adaptive-layer A)

- **KC families**: lexeme, chunk, construction, verb-form, can-do function, phonological contrast.
- **Q-matrix**: item → KCs (multi-skill, PFA-friendly), derived from items so there is one source of truth.
- **Prerequisite graph**: explicit, validated **acyclic**, following the methodology 3.5 sequence
  (present verb forms → ser/estar → preterite → imperfect → aspect contrast → por/para → subjunctive chunks).
  The policy may only offer KCs whose prerequisites are mastered (ALEKS "ready to learn").

## Where the LLM sits (and the guardrails)

The LLM is **behind** the deterministic layers (adaptive-layer D/E; methodology 4.5/7.3/8.4):
- It never sets difficulty — the **measurement model (Elo)** does. Generated items carry `elo_difficulty=0`
  until the engine sets it.
- It never controls sequencing — `policy.py` does.
- Generated content is **not servable** (`Item.is_servable == False`) until the **validator** (`app/content/
  validator.py`) confirms it is in the frequency band and at 95–98% coverage; out-of-band/hallucinated content
  is rejected and logged (`CONTENT_REJECTED`), with a bounded regeneration loop.
- Corrective feedback is verified against a **curated Spanish rule table**, not free generation; with no live
  key, a deterministic provider stands in and the *validator* (the load-bearing part) is what is tested.
- No high-stakes ASR gating; pronunciation scored for **intelligibility, not nativeness** (4.2).

## End-to-end data flow (the Stage-1 slice)

1. **Onboarding / needs analysis** (`app/onboarding/needs.py`, 0.4): sets dialect/formality/domains, seeds
   the Ideal L2 Self (6.2) and the prioritized can-do targets.
2. **Adaptive placement** (`app/onboarding/placement.py`, 0.3): EI + C-test items → Elo seed ability +
   estimated CEFR (measured, not self-reported). Fresh items, anti-gaming (0.5).
3. **Session / practice** (outer loop): `policy.select_next` serves frequency-ordered, productive-direction
   items and due FSRS reviews; each attempt updates BKT/FSRS/Elo and may emit MASTERY_ADVANCE / SLIP /
   WHEEL_SPIN events.
4. **Spontaneous production** (`app/production`): timed task with CAF/planning dial; communication-first
   scoring; utterance-fluency metrics; one focused correction in a deferred debrief; mandatory re-production.
5. **Dashboard / Open Learner Model** (`app/onboarding/dashboard.py` + `app/web`): can-do milestones + CEFR +
   measured fluency + hours toward FSI + proximal/distal goals + the anti-gaming triangulation panel and any
   divergence flags from the eval layer.

## Speech layer (Stage 1) — deterministic measurement core, GPL-isolated

The speech layer adds real-audio recording, analysis, and calibrated feedback, wired into the existing
production/feedback loop. It keeps **deterministic measurement as the source of truth** and uses any LLM only
to word feedback (the spec's central anti-hallucination principle).

```
[browser] recorder.js : getUserMedia + AudioWorklet (16k mono WAV) + hi-fi mode + pitch/pace/stress visuals
   → POST /api/speech/{learner}/record  (consent-gated; raw audio discarded after analysis)
[app] session.speech_record  →  app/speech_adapter.analyze_recording  ──subprocess──►  [speech/ process, GPL]
                                                                                          speech.cli → pipeline:
   ┌──────────────────────────────────────────────────────────────────────────────────────────────────────┐
   │ fluency.py (de Jong/Parselmouth: speed/breakdown + F0) · asr.py (scripted/▢faster-whisper + confidence) │
   │ clauses.py (mid/end-clause pause location) · pronunciation.py (intelligibility, multi-dialect, prosody) │
   └──────────────────────────────────────────────────────────────────────────────────────────────────────┘
   ◄── SpeechAnalysis (JSON) ──
[app] → to_fluency_metrics (EXISTING 0.1 interface) → learner.fluency
      → confidence-gated phonological-KC updates → existing BKT/Elo + FSRS
      → EXISTING CF gate (deferred, ONE item, prosody-first) → grounded wording (never beyond the transcript)
      → low ASR confidence ⇒ degrade to encouragement + re-record (no asserted correction)
      → re-record/compare closes the modified-output loop
```

- **License isolation**: the GPL pieces (Parselmouth, the de Jong method) live ONLY in `speech/` and run in a
  separate process; the app reaches them via `subprocess` (`speech.cli`), so no copyleft is linked into the
  app. Verified: `app.speech_adapter` does not import parselmouth. openSMILE is excluded. See LICENSES_SPEECH.md.
- **Safety**: intelligibility-not-nativeness (dialect variants never penalized), no high-stakes ASR gating,
  conservative confidence gating, and **user-facing phoneme scores OFF** behind a feature flag + a Stage-2
  benchmark gate (no open Spanish phoneme benchmark exists).
- **Privacy**: explicit consent required; **features-not-audio default** (raw WAV discarded, `AUDIO_DISCARDED`
  logged); minors never stored/trained on.

## Determinism & testability

Library functions never read the wall clock or RNG implicitly: `now: datetime` is always passed in; the
synthetic-learner simulation uses an explicit seed. This makes the engine reproducible and the test suite
(unit + simulation + generation validators + API E2E + real-audio fixtures) stable.

## Tech-stack note (environment-driven)

No Node/Homebrew was available; Python 3.9 + pip + git were. The stack is therefore **Python (FastAPI engine
+ REST) with a build-free vanilla-JS frontend** — zero bundler dependency, browser-loadable for the required
end-to-end validation. This is a deviation only in *implementation language*, not in any spec directive; see
SPEC_TRACE.md "Deviations".
