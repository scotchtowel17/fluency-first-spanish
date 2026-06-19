# Fluency-First Spanish — Stage 1 vertical slice

An evidence-based, **fluency-first** Spanish learning engine for English speakers.
It implements the **Stage 1 core fluency engine** (methodology spec rev.3, Sec. 9)
wired to the **Stage 1 cold-start adaptive engine** (adaptive-learning-layer
best-practices, Recommendations Stage 1).

A new learner can: complete a needs-analysis onboarding (0.4) and an adaptive
EI + C-test placement (0.3); receive frequency-ordered, **productive-direction**
practice (2.3, 2.4) scheduled by **FSRS** (2.1) and gated by per-KC **BKT** mastery
(P ≥ 0.95) under a **prerequisite graph** and an **~85% target-success** policy;
produce spontaneous output scored for **communication** with one focused correction
under the **corrective-feedback policy** (4.5); and see an honest, **gaming-resistant**
Open Learner Model dashboard (0.5, 6.7).

The LLM sits **behind** a deterministic policy + validation layer: it never sets
difficulty (the measurement/Elo model does) and never controls sequencing; generated
content is not servable until the validator confirms it is in-band (7.3, adaptive-layer D/E).

## Architecture & traceability
- [ARCHITECTURE.md](ARCHITECTURE.md) — design, the two-spec composition, inner/outer loop.
- [SPEC_TRACE.md](SPEC_TRACE.md) — every `-> BUILD` directive → module → test, plus deviations.

## Layout
```
app/contracts   typed data contracts (KC schema, items, events, FSRS, learner model)   [WS-A]
app/data        frequency corpus + 70-KC / 201-item curriculum + acyclic prereq graph  [WS-A]
app/engine      Elo, BKT, FSRS, sequencing policy, synthetic-learner simulation         [WS-B]
app/content     LLM providers + generator + the validator GUARD + comprehension         [WS-C]
app/production  spontaneous-production tasks, utterance-fluency metrics, CF engine       [WS-D]
app/eval        Goodhart harness (replay + A/B), wheel-spin/gaming/divergence, ABROCA    [WS-F]
app/onboarding  needs analysis, placement, dashboard / Open Learner Model               [WS-E]
app/api         FastAPI app + session orchestrator (wires everything)                   [WS-E]
app/web         build-free vanilla-JS SPA                                               [WS-E]
tests           unit + synthetic-learner simulation + content validators + API E2E
```

## Run it
```bash
cd fluency-first-spanish
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt   # first time
./run.sh                      # uvicorn on http://127.0.0.1:8000
# open http://127.0.0.1:8000 in a browser
```

## Tests
```bash
.venv/bin/python -m pytest            # 138 tests: unit + simulation + validators + API E2E
.venv/bin/python scripts/e2e_flow.py  # real end-to-end run over live HTTP -> runs/e2e_trace.md
```

## Status
- 138 automated tests pass (engine unit cases hand-verified; synthetic-learner simulation
  converges into the [0.70, 0.95] success band near 0.85 with monotonic mastery and no
  prerequisite violations; content red-team; full API E2E).
- An adversarial multi-agent self-review ran over correctness, spec guardrails, and security;
  all 15 confirmed findings were fixed.
- LLM content generation defaults to a deterministic in-band provider (no API key required);
  set `ANTHROPIC_API_KEY` and use `get_provider(prefer_llm=True)` to enable the live provider
  behind the same validator guard.

## Next slice (Stage 2)
Personalization: schedule comprehensible input as its own channel; individualized BKT
(learn-rate first); contextual bandit for exercise-type selection rewarded on learning gains;
real audio + ASR for HVPT pronunciation and true utterance-fluency extraction; pragmatics and
conversation-management modules. See SPEC_TRACE.md "Known gaps".
