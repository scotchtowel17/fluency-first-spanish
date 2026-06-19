"""FastAPI application: REST routes + static frontend mount.

Thin transport layer. All logic lives in app/api/session.py and the workstream
modules; routes only translate HTTP <-> the view schemas.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import schemas as S
from app.api import session as sess

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="Fluency-First Spanish — Stage 1", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/health")
def health() -> dict:
    return {"ok": True, "kcs": len(sess.CURRICULUM.kcs), "items": len(sess._ITEMS)}


def _guard(fn):
    try:
        return fn()
    except sess.ConsentRequired as e:
        raise HTTPException(status_code=403, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---- onboarding ----
@app.post("/api/onboarding", response_model=S.OnboardingResponse)
def onboarding(req: S.OnboardingRequest) -> S.OnboardingResponse:
    learner_id = sess.STORE.create(req)
    return S.OnboardingResponse(learner_id=learner_id)


# ---- placement ----
@app.get("/api/placement/{learner_id}/next", response_model=S.PlacementNextResponse)
def placement_next(learner_id: str):
    return _guard(lambda: sess.placement_next(learner_id))


@app.post("/api/placement/{learner_id}/respond")
def placement_respond(learner_id: str, req: S.PlacementRespondRequest):
    return _guard(lambda: sess.placement_respond(learner_id, req.item_id, req.response))


# ---- session / practice ----
@app.get("/api/session/{learner_id}/next", response_model=S.SessionNextResponse)
def session_next(learner_id: str):
    return _guard(lambda: sess.session_next(learner_id))


@app.post("/api/session/{learner_id}/attempt", response_model=S.AttemptResponse)
def session_attempt(learner_id: str, req: S.AttemptRequest):
    return _guard(lambda: sess.session_attempt(learner_id, req))


# ---- production / speaking ----
@app.get("/api/production/{learner_id}/tasks", response_model=S.TasksResponse)
def production_tasks(learner_id: str):
    return _guard(lambda: sess.production_tasks(learner_id))


@app.post("/api/production/{learner_id}/start", response_model=S.ProductionStartResponse)
def production_start(learner_id: str, req: S.ProductionStartRequest):
    return _guard(lambda: sess.production_start(learner_id, req))


@app.post("/api/production/{learner_id}/submit", response_model=S.ProductionSubmitResponse)
def production_submit(learner_id: str, req: S.ProductionSubmitRequest):
    return _guard(lambda: sess.production_submit(learner_id, req))


@app.post("/api/production/{learner_id}/reproduce", response_model=S.ReproduceResponse)
def production_reproduce(learner_id: str, req: S.ReproduceRequest):
    return _guard(lambda: sess.production_reproduce(learner_id, req))


# ---- dashboard / OLM ----
@app.get("/api/dashboard/{learner_id}", response_model=S.DashboardResponse)
def dashboard(learner_id: str):
    return _guard(lambda: sess.dashboard(learner_id))


# ---- speech layer ----
@app.post("/api/speech/{learner_id}/consent")
def speech_consent(learner_id: str, req: S.SpeechConsentRequest):
    return _guard(lambda: sess.speech_consent(learner_id, req))


@app.post("/api/speech/{learner_id}/record", response_model=S.SpeechFeedbackResponse)
def speech_record(learner_id: str, req: S.SpeechRecordRequest):
    return _guard(lambda: sess.speech_record(learner_id, req))


@app.post("/api/speech/{learner_id}/rerecord", response_model=S.SpeechRerecordResponse)
def speech_rerecord(learner_id: str, req: S.SpeechRerecordRequest):
    return _guard(lambda: sess.speech_rerecord(learner_id, req))


@app.get("/api/speech/phoneme-gate", response_model=S.PhonemeGateResponse)
def speech_phoneme_gate():
    return sess.phoneme_gate()
