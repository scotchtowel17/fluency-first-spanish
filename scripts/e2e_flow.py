"""Real end-to-end flow driver over HTTP against the live server.

Drives the exact endpoints the browser SPA calls (onboarding -> placement ->
practice -> production -> reproduction -> dashboard) over real TCP via httpx,
captures a human-readable trace, and asserts the spec guardrails hold on the
deployed path. Plays a knowledgeable learner (reads the deterministic expected
answers from the local curriculum) so mastery progression is visible.

Usage:  .venv/bin/python scripts/e2e_flow.py [base_url]
Writes: runs/e2e_trace.md
"""
from __future__ import annotations

import os
import sys

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.data import build_curriculum  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
_, ITEMS = build_curriculum()
LINES: list = []


def log(s: str = "") -> None:
    LINES.append(s)
    print(s)


def expected_answer(item_id: str) -> str:
    it = ITEMS.get(item_id)
    if it is None:
        return "respuesta"
    if it.item_type.value == "c_test":
        return " ".join(it.expected) if it.expected else "respuesta"
    if it.expected:
        return it.expected[0]
    return "respuesta"  # open / comprehension items


def main() -> int:
    c = httpx.Client(base_url=BASE, timeout=15.0)
    assert c.get("/health").json()["ok"]
    log("# Real end-to-end run (live HTTP)\n")
    log(f"server: {BASE}\n")

    # 1) Onboarding / needs analysis (0.4)
    lid = c.post("/api/onboarding", json={
        "dialect": "mexican", "formality": "both", "domains": ["travel", "family_heritage"],
        "ideal_l2_self": "Chat comfortably with my partner's family in Mexico at dinner.",
        "production_onset": "early",
    }).json()["learner_id"]
    log(f"## 1. Onboarding -> learner `{lid}` (dialect=mexican, domains=travel+family)\n")

    # 2) Adaptive placement (EI + C-test, 0.3)
    log("## 2. Placement (EI + C-test)")
    n = 0
    while True:
        nxt = c.get(f"/api/placement/{lid}/next").json()
        if nxt["done"]:
            r = nxt["result"]
            log(f"- placed: EI={r['ei_score']:.2f} C-test={r['c_test_score']:.2f} "
                f"-> **{r['estimated_cefr']}** (ability seed {r['initial_ability']:.1f})\n")
            break
        it = nxt["item"]
        c.post(f"/api/placement/{lid}/respond",
               json={"item_id": it["id"], "response": expected_answer(it["id"])})
        n += 1
    assert n == 11

    # 3) Practice session (real engine: policy + BKT + FSRS + Elo)
    log("## 3. Practice (deterministic policy; productive-direction; 85% target)")
    kinds, mastered_events, productive, served = {}, 0, 0, 0
    for _ in range(60):
        nxt = c.get(f"/api/session/{lid}/next").json()
        if nxt["done"]:
            break
        it = nxt["item"]
        kinds[nxt["kind"]] = kinds.get(nxt["kind"], 0) + 1
        if it["direction"] == "productive":
            productive += 1
        out = c.post(f"/api/session/{lid}/attempt", json={
            "item_id": it["id"], "response": expected_answer(it["id"]),
            "latency_ms": 1400, "planning_time_used_s": 0,
        }).json()
        served += 1
        if "mastery_advance" in out.get("events", []):
            mastered_events += 1
    log(f"- served {served} items; kinds={kinds}; productive-direction={productive}; "
        f"mastery-advance events={mastered_events}\n")
    assert productive > 0, "must serve productive-direction items (2.3)"

    # 4) Spontaneous production + deferred CF + modified-output loop (4.5)
    log("## 4. Spontaneous production (free; deferred correction; reproduction)")
    tasks = c.get(f"/api/production/{lid}/tasks").json()["tasks"]
    kc = tasks[0]["kc_id"]
    start = c.post(f"/api/production/{lid}/start",
                   json={"can_do_kc": kc, "caf_target": "fluency"}).json()["item"]
    log(f"- task: {tasks[0]['label']} (fluency target; planning={start['planning_time_s']}s, "
        f"limit={start['time_limit_s']}s, focus form='{start['target_form']}')")
    assert start["planning_time_s"] == 0  # fluency => no planning, time pressure (1.4)
    sub = c.post(f"/api/production/{lid}/submit", json={
        "item_id": start["id"], "transcript": "Hola, este... quiero un café, por favor. Gracias.",
    }).json()
    fm = sub["fluency_metrics"]
    log(f"- communication score: {sub['communication_score']:.2f}")
    log(f"- measured fluency: artic_rate={fm['articulation_rate']:.2f} syll/s, "
        f"mean_run={fm['mean_length_of_run']:.1f}, mid_clause_pause={fm['mid_clause_pause_ratio']:.2f}, "
        f"filled_pause={fm['filled_pause_ratio']:.2f}")
    if sub["debrief"]:
        d = sub["debrief"]
        assert d["timing"] == "deferred_debrief"  # free production NEVER interrupted (4.5)
        assert d["requires_reproduction"]
        log(f"- deferred debrief: {d['cf_type']} on '{d['target_form']}' -> "
            f"\"{d['message']}\" (reproduction required)")
        rep = c.post(f"/api/production/{lid}/reproduce",
                     json={"text": f"{d['target_form']} un café", "target_form": d["target_form"]}).json()
        log(f"- reproduction loop closed: {rep['closed']}\n")
        assert rep["closed"]

    # 5) Dashboard / Open Learner Model (6.7) — measured, triangulated
    dash = c.get(f"/api/dashboard/{lid}").json()
    log("## 5. Dashboard (Open Learner Model — measured competence)")
    log(f"- estimated CEFR: **{dash['cefr_estimate']}**")
    log(f"- lexical coverage: {dash['coverage_pct']*100:.1f}% of everyday speech")
    log(f"- KCs mastered: {dash['kc_mastered']}/{dash['kc_total']}")
    log(f"- can-dos achieved: {sum(1 for x in dash['can_dos'] if x['achieved'])}/{len(dash['can_dos'])}")
    tr = dash["triangulation"]
    log(f"- triangulation: accuracy={tr['accuracy']:.2f}, comprehension={tr['comprehension']:.2f}, "
        f"fluency_rate={dash['fluency']['articulation_rate']:.2f}")
    log(f"- hours toward FSI roadmap: {dash['learning_hours']:.2f}h (input {dash['input_hours']:.2f}h)")
    log(f"- proximal goal: {dash['proximal_goal']}")
    log(f"- distal (Ideal L2 Self): {dash['distal_goal']}")
    log(f"- divergence/wheel-spin flags: {dash['flags'] or 'none'}\n")

    # guardrails
    assert dash["cefr_estimate"] in {"A1", "A2", "B1", "B2", "C1", "C2"}
    assert "accuracy" in tr and "comprehension" in tr  # no single proxy
    assert dash["kc_total"] >= 1

    log("## RESULT: full flow green over live HTTP — no dead ends; guardrails held.")
    os.makedirs("runs", exist_ok=True)
    with open("runs/e2e_trace.md", "w") as f:
        f.write("\n".join(LINES) + "\n")
    log("\n(trace written to runs/e2e_trace.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
