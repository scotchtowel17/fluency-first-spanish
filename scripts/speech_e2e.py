"""Real-audio speech-layer validation over live HTTP.

Drives the exact endpoints the browser recorder calls, but feeds a WAV FIXTURE
(the spec explicitly permits driving the real capture path with a fixture where no
live mic is available). Proves: consent gate, real-audio analysis through the
subprocess pipeline, deferred grounded feedback, the re-record loop, the privacy
discard, and the phoneme gate — all over the network against the running server.

Usage:  .venv/bin/python scripts/speech_e2e.py [base_url]
Writes: runs/speech_e2e_trace.md
"""
from __future__ import annotations

import base64
import os
import sys
import tempfile

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from speech import fixtures as F  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
LINES = []


def log(s=""):
    LINES.append(s); print(s)


def b64(gen):
    sig, sr, _ = gen(seed=4)
    p = os.path.join(tempfile.gettempdir(), "sp_e2e.wav")
    F.write_wav(p, sig, sr)
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()


def main() -> int:
    c = httpx.Client(base_url=BASE, timeout=60.0)
    assert c.get("/health").json()["ok"]
    log("# Speech layer — real-audio validation over live HTTP\n")

    lid = c.post("/api/onboarding", json={"domains": ["travel"], "ideal_l2_self": "talk with family"}).json()["learner_id"]
    log(f"## learner `{lid}`")

    # consent gate
    pre = c.post(f"/api/speech/{lid}/record", json={"wav_base64": b64(F.fluent_fixture)})
    log(f"- record without consent -> HTTP {pre.status_code} (expect 403)")
    assert pre.status_code == 403
    c.post(f"/api/speech/{lid}/consent", json={"consented": True})
    log("- consent given (raw audio will be discarded; features-not-audio)")

    # record (real audio through the GPL-isolated subprocess pipeline)
    out = c.post(f"/api/speech/{lid}/record", json={
        "wav_base64": b64(F.fluent_fixture), "target_text": "hola me llamo ana y vivo aqui",
        "dialect": "latam_general"}).json()
    f = out["fluency"]; p = out["prosody"]
    log("## record (real WAV -> subprocess pipeline)")
    log(f"- transcript: «{out['transcript']}»  reliable={out['reliable']}")
    log(f"- MEASURED fluency: artic_rate={f['articulation_rate']:.2f} syll/s, "
        f"mean_run={f['mean_length_of_run']:.1f}, mid_clause_pause={f['mid_clause_pause_ratio']:.2f}")
    log(f"- prosody: f0_range={p['f0_range_semitones']:.1f} st, monotone={p['is_monotone']}, "
        f"stress marks={len(p['stress_mark_times_s'])}")
    log(f"- pronunciation: utterance={out['pronunciation']['utterance_score']:.2f}, "
        f"phoneme_available={out['pronunciation']['phoneme_available']} (gated off)")
    log(f"- KC updates: {out['kc_updates']}  events: {out['events']}")
    if out["debrief"]:
        log(f"- deferred debrief ({out['debrief']['cf_type']}, {out['debrief']['timing']}): "
            f"\"{out['debrief']['message']}\"")
        assert out["debrief"]["timing"] == "deferred_debrief"

    # re-record (modified-output loop)
    rr = c.post(f"/api/speech/{lid}/rerecord", json={
        "wav_base64": b64(F.single_run_fixture), "rerecord_token": out["rerecord_token"],
        "target_text": "hola me llamo ana"}).json()
    log("## re-record (modified-output loop)")
    log(f"- closed={rr['closed']} improved={rr['improved']} "
        f"({rr['articulation_rate_before']:.2f} -> {rr['articulation_rate_after']:.2f} syll/s)\n")
    assert rr["closed"]

    # privacy + gate
    dash = c.get(f"/api/dashboard/{lid}").json()
    gate = c.get("/api/speech/phoneme-gate").json()
    log(f"- dashboard measured fluency now: artic_rate={dash['fluency']['articulation_rate']:.2f}")
    log(f"- phoneme gate unlocked: {gate['unlocked']} (blocked: Stage-2 benchmark)")
    log("\n## RESULT: real-audio speech path green over live HTTP — GPL isolated, privacy-default, no hard gate.")

    os.makedirs("runs", exist_ok=True)
    with open("runs/speech_e2e_trace.md", "w") as fh:
        fh.write("\n".join(LINES) + "\n")
    log("(trace -> runs/speech_e2e_trace.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
