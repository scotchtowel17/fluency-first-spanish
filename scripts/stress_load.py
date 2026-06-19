"""Concurrency + load stress against the live server.

Spawns many concurrent learners, each running a full flow, to surface races
(learner-id collisions, cross-learner contamination, 500s) and measure latency.

Usage:  .venv/bin/python scripts/stress_load.py [base_url] [n_learners] [practice_steps]
"""
from __future__ import annotations

import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.data import build_curriculum  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 25

_, ITEMS = build_curriculum()
_latencies: list = []
_lat_lock = threading.Lock()
_errors: list = []


def _ans(item_id: str) -> str:
    it = ITEMS.get(item_id)
    if it is None:
        return "x"
    if it.item_type.value == "c_test":
        return " ".join(it.expected) if it.expected else "x"
    return it.expected[0] if it.expected else "respuesta"


def _timed(client, method, path, **kw):
    t = time.perf_counter()
    r = client.request(method, path, **kw)
    dt = (time.perf_counter() - t) * 1000
    with _lat_lock:
        _latencies.append(dt)
    if r.status_code >= 500:
        _errors.append(f"{method} {path} -> {r.status_code}")
    return r


def run_one(i: int) -> dict:
    client = httpx.Client(base_url=BASE, timeout=30.0)
    lid = _timed(client, "POST", "/api/onboarding",
                 json={"domains": ["travel"], "ideal_l2_self": f"learner {i}"}).json()["learner_id"]
    # placement
    while True:
        nxt = _timed(client, "GET", f"/api/placement/{lid}/next").json()
        if nxt["done"]:
            break
        _timed(client, "POST", f"/api/placement/{lid}/respond",
               json={"item_id": nxt["item"]["id"], "response": _ans(nxt["item"]["id"])})
    # practice
    mastered = 0
    for _ in range(STEPS):
        nxt = _timed(client, "GET", f"/api/session/{lid}/next").json()
        if nxt["done"]:
            break
        out = _timed(client, "POST", f"/api/session/{lid}/attempt",
                     json={"item_id": nxt["item"]["id"], "response": _ans(nxt["item"]["id"]),
                           "latency_ms": 1200}).json()
        if "mastery_advance" in out.get("events", []):
            mastered += 1
    dash = _timed(client, "GET", f"/api/dashboard/{lid}").json()
    client.close()
    return {"lid": lid, "i": i, "mastered_events": mastered,
            "kc_mastered": dash["kc_mastered"], "distal": dash["distal_goal"]}


def main() -> int:
    assert httpx.Client(base_url=BASE).get("/health").json()["ok"]
    t0 = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=min(32, N)) as ex:
        futs = [ex.submit(run_one, i) for i in range(N)]
        for f in as_completed(futs):
            results.append(f.result())
    wall = time.perf_counter() - t0

    ids = [r["lid"] for r in results]
    lat = sorted(_latencies)
    print(f"learners: {len(results)}  requests: {len(_latencies)}  wall: {wall:.2f}s")
    print(f"unique learner ids: {len(set(ids))} / {len(ids)}  "
          f"({'NO COLLISIONS' if len(set(ids)) == len(ids) else 'COLLISION!'})")
    print(f"5xx errors: {len(_errors)}  {_errors[:5]}")
    if lat:
        print(f"latency ms  p50={statistics.median(lat):.1f}  "
              f"p95={lat[int(len(lat)*0.95)-1]:.1f}  max={lat[-1]:.1f}  "
              f"throughput={len(_latencies)/wall:.0f} req/s")
    # cross-learner contamination check: each learner's distal goal must match its own input
    bad = [r for r in results if r["distal"] != f"learner {r['i']}"]
    print(f"cross-learner contamination: {len(bad)} "
          f"({'CLEAN' if not bad else 'CONTAMINATED'})")
    ok = (len(set(ids)) == len(ids)) and not _errors and not bad
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
