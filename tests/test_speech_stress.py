"""Speech-layer battle-testing: audio edge-case fuzzing + the lock-free-analysis
concurrency invariant. Adversarial/corrupt audio must degrade gracefully (never
500), and the slow subprocess analysis must run OUTSIDE the global store lock.
"""
from __future__ import annotations

import base64
import io
import os
import tempfile
import threading
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from speech import fixtures as F

client = TestClient(app)


def _wav_bytes(samples: np.ndarray, sr: int = 16000, channels: int = 1) -> bytes:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def _consented_learner():
    lid = client.post("/api/onboarding", json={"domains": ["travel"]}).json()["learner_id"]
    client.post(f"/api/speech/{lid}/consent", json={"consented": True})
    return lid


def _post(lid, b64):
    return client.post(f"/api/speech/{lid}/record", json={"wav_base64": b64, "target_text": "hola me llamo ana"})


# ---- edge-case fuzzing: must never 500 ----

def test_valid_wav_ok():
    lid = _consented_learner()
    sig, sr, _ = F.fluent_fixture(seed=1)
    r = _post(lid, _b64(_wav_bytes(sig, sr)))
    assert r.status_code == 200 and r.json()["reliable"] is True


@pytest.mark.parametrize("name,raw", [
    ("riff_garbage", b"RIFF" + b"\x00" * 60 + b"junkjunkjunk"),       # WAV magic but unparseable
    ("silence", None),                                                # pure silence
    ("too_short", None),                                              # < 0.3s
    ("clipping", None),                                               # fully clipped
    ("stereo", None),                                                 # 2-channel
    ("odd_sr", None),                                                 # 22050 Hz
    ("nan_inf", None),                                                # non-finite samples
])
def test_corrupt_or_ood_audio_degrades_not_500(name, raw):
    lid = _consented_learner()
    if raw is None:
        if name == "silence":
            raw = _wav_bytes(np.zeros(16000, dtype=np.float32))
        elif name == "too_short":
            raw = _wav_bytes(np.ones(800, dtype=np.float32) * 0.2)  # 0.05s
        elif name == "clipping":
            raw = _wav_bytes(np.ones(16000, dtype=np.float32))
        elif name == "stereo":
            raw = _wav_bytes(np.tile(F.fluent_fixture(seed=1)[0], (1,)), channels=2)
        elif name == "odd_sr":
            sig, _, _ = F.fluent_fixture(seed=1)
            raw = _wav_bytes(sig, sr=22050)
        elif name == "nan_inf":
            s = F.fluent_fixture(seed=1)[0].copy()
            s[100:110] = np.inf
            s = np.nan_to_num(s, posinf=2.0, neginf=-2.0)  # WAV can't hold inf; emulate overflow
            raw = _wav_bytes(s)
    r = _post(lid, _b64(raw))
    assert r.status_code == 200, f"{name}: {r.status_code} {r.text[:200]}"
    body = r.json()
    # whatever the audio, the response is well-formed and feedback is safe (no crash)
    assert "reliable" in body and "fluency" in body


def test_non_wav_rejected_400():
    lid = _consented_learner()
    assert _post(lid, _b64(b"this is not a wav at all, just text")).status_code == 400


def test_empty_audio_rejected_400():
    lid = _consented_learner()
    assert _post(lid, _b64(b"RIFF")).status_code == 400  # < 44 bytes


def test_oversize_audio_422():
    lid = _consented_learner()
    huge = "Q" * 8_000_001  # over the 8MB base64 cap
    assert client.post(f"/api/speech/{lid}/record", json={"wav_base64": huge}).status_code == 422


# ---- concurrency invariant: analysis runs LOCK-FREE ----

def test_subprocess_analysis_runs_outside_store_lock(monkeypatch):
    """The ~500ms subprocess analysis must NOT hold the global store lock (else every
    other session op stalls). Deterministic check: while analyze_recording runs, the
    lock must be acquirable from another thread."""
    from app.api import session as s

    real = s.analyze_recording
    lock_was_free = {"ok": None}

    def spy(*a, **k):
        # Probe from a SEPARATE thread: _STORE_LOCK is reentrant, so a same-thread
        # acquire would succeed even if held. A different thread can only acquire it
        # if speech_record is NOT holding it during analysis.
        probe = {}

        def _probe():
            got = s._STORE_LOCK.acquire(blocking=False)
            probe["free"] = got
            if got:
                s._STORE_LOCK.release()

        t = threading.Thread(target=_probe)
        t.start()
        t.join()
        lock_was_free["ok"] = probe["free"]
        return real(*a, **k)

    monkeypatch.setattr(s, "analyze_recording", spy)
    lid = _consented_learner()
    sig, sr, _ = F.fluent_fixture(seed=1)
    _post(lid, _b64(_wav_bytes(sig, sr)))
    assert lock_was_free["ok"] is True, "global store lock was held during the subprocess analysis"


def test_concurrent_records_do_not_corrupt_state():
    # 6 learners record concurrently; each must get its own consistent result
    import concurrent.futures as cf
    lids = [_consented_learner() for _ in range(6)]
    sig, sr, _ = F.fluent_fixture(seed=1)
    b = _b64(_wav_bytes(sig, sr))

    def go(lid):
        return client.post(f"/api/speech/{lid}/record",
                           json={"wav_base64": b, "target_text": "hola me llamo ana"}).status_code
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        codes = list(ex.map(go, lids))
    assert all(c == 200 for c in codes)
    # each learner has exactly one SPEECH_ANALYZED event (no cross-contamination)
    from app.api import session as s
    from app.contracts import EventType
    for lid in lids:
        assert len(s.STORE.get(lid).log.of_type(EventType.SPEECH_ANALYZED)) == 1
