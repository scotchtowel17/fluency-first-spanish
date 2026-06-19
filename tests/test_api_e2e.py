"""API-level end-to-end test: the full learner flow through the real stack.

onboarding -> placement -> practice (several attempts, real engine) -> production
(+ modified-output reproduction) -> dashboard. Asserts the slice's guardrails hold
end to end (measured progress, productive-direction default, deferred CF in free
production, no single proxy gating, no dead ends).
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.main import app

client = TestClient(app)


def _onboard():
    r = client.post("/api/onboarding", json={
        "dialect": "mexican", "formality": "both", "domains": ["travel", "family_heritage"],
        "ideal_l2_self": "Chat with my partner's family at dinner.", "production_onset": "early",
    })
    assert r.status_code == 200
    return r.json()["learner_id"]


def test_full_flow_no_dead_ends():
    lid = _onboard()

    # ---- placement: walk the whole battery ----
    steps = 0
    while True:
        nxt = client.get(f"/api/placement/{lid}/next").json()
        if nxt["done"]:
            assert nxt["result"]["estimated_cefr"] in {"A1", "A2", "B1", "B2", "C1", "C2"}
            break
        item = nxt["item"]
        # answer EI by "repeating" (we don't have the target, give partial) / C-test gibberish
        resp = "casa es grande" if item["item_type"] == "elicited_imitation" else "vivo trabajo"
        client.post(f"/api/placement/{lid}/respond", json={"item_id": item["id"], "response": resp})
        steps += 1
        assert steps < 50  # terminates
    assert steps == 11  # 8 EI + 3 C-test

    # ---- practice: 25 attempts, always answering correctly with the engine's expected ----
    served_kinds = set()
    productive_seen = False
    for _ in range(25):
        nxt = client.get(f"/api/session/{lid}/next").json()
        if nxt["done"]:
            break
        item = nxt["item"]
        served_kinds.add(nxt["kind"])
        if item["direction"] == "productive":
            productive_seen = True
        # respond using the served item's known answer where we can infer it; otherwise blank
        ans = _good_answer(lid, item)
        out = client.post(f"/api/session/{lid}/attempt", json={
            "item_id": item["id"], "response": ans, "latency_ms": 1500, "planning_time_used_s": 0,
        }).json()
        assert "post_mastery" in out and 0.0 <= out["post_mastery"] <= 1.0
    assert productive_seen, "productive-direction items must be served (2.3)"

    # ---- production: a free task; correction is deferred to the debrief (4.5) ----
    tasks = client.get(f"/api/production/{lid}/tasks").json()["tasks"]
    assert tasks, "needs analysis should yield can-do tasks"
    can_do = tasks[0]["kc_id"]
    start = client.post(f"/api/production/{lid}/start", json={"can_do_kc": can_do, "caf_target": "fluency"}).json()
    item = start["item"]
    assert item["planning_time_s"] == 0  # fluency target => no planning, time pressure (1.4)
    sub = client.post(f"/api/production/{lid}/submit", json={
        "item_id": item["id"], "transcript": "Hola, este... quiero un cafe, por favor.",
    }).json()
    assert 0.0 <= sub["communication_score"] <= 1.0
    assert sub["fluency_metrics"]["articulation_rate"] > 0  # measured fluency, not latency
    if sub["debrief"]:
        # free production => deferred, never immediate; loop must be closeable
        assert sub["debrief"]["timing"] == "deferred_debrief"
        assert sub["debrief"]["requires_reproduction"] is True
        tf = sub["debrief"]["target_form"]
        rep = client.post(f"/api/production/{lid}/reproduce", json={
            "text": f"{tf} un cafe", "target_form": tf,
        }).json()
        assert rep["closed"] is True

    # ---- dashboard: measured competence + triangulation, no single proxy gate ----
    dash = client.get(f"/api/dashboard/{lid}").json()
    assert dash["cefr_estimate"] in {"A1", "A2", "B1", "B2", "C1", "C2"}
    assert "triangulation" in dash and "accuracy" in dash["triangulation"]
    assert isinstance(dash["can_dos"], list)
    assert dash["kc_total"] >= 1  # the learner has encountered KCs
    assert dash["learning_hours"] >= 0
    # the honest dashboard exposes independent signals (anti-gaming, 0.5)
    assert set(["accuracy", "comprehension"]).issubset(dash["triangulation"].keys())


def _good_answer(lid, item):
    """Best-effort correct answer: read the learner's served item's expected from
    the server-side item bank (test introspection only)."""
    from app.api import session as s
    real = s.STORE.get(lid).items[item["id"]]
    if real.item_type.value == "minimal_pair":
        return real.expected[0] if real.expected else ""
    if real.expected:
        return real.expected[0]
    return "respuesta"  # open/comprehension items: non-empty


def test_unknown_learner_404():
    assert client.get("/api/session/NOPE/next").status_code == 404
    assert client.get("/api/dashboard/NOPE").status_code == 404


def test_health():
    h = client.get("/health").json()
    assert h["ok"] and h["kcs"] >= 50 and h["items"] >= 200
