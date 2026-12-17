import logging
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..schemas import AnswerRequest, FeedbackRequest
from ..pipeline import Platform
from ..config import SETTINGS
from ..storage.sqlite import log_feedback
from ..monitoring.metrics import snapshot

app = FastAPI(title="Diabetes GenAI Reliability Platform", version="1.0.0")
logger = logging.getLogger(__name__)
_system = None
_system_lock = Lock()


def system():
    global _system
    if _system is None:
        with _system_lock:
            if _system is None:
                _system = Platform.load_default()
    return _system


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    # Never reflect rejected question text or other raw input in errors.
    return JSONResponse(status_code=422, content={"detail": "Invalid request. Check the required fields."})


def unavailable(operation, exc):
    # Avoid logging raw questions, credentials, filesystem paths or exception messages.
    logger.error("%s failed (%s)", operation, type(exc).__name__)
    return HTTPException(status_code=503, detail="Service unavailable. Check local configuration and try again.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    try:
        system()
    except Exception as exc:
        raise unavailable("Readiness", exc) from None
    return {"status": "ready"}


@app.post("/v1/answer")
def answer(req: AnswerRequest):
    if not req.question.strip() or len(req.question) > 4000:
        raise HTTPException(status_code=422, detail="Enter a question of 1–4000 characters.")
    try:
        platform = system()
    except Exception as exc:
        raise unavailable("Initialization", exc) from None
    try:
        return platform.answer(req.question.strip(), req.user_role)
    except Exception as exc:
        logger.error("Answer failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Unable to complete the request. No answer was returned.") from None


@app.post("/v1/feedback")
def feedback(req: FeedbackRequest):
    if not req.trace_id.strip() or len(req.trace_id) > 128 or len(req.comment) > 1000:
        raise HTTPException(status_code=422, detail="Invalid feedback fields.")
    try:
        saved = log_feedback(SETTINGS.db_path, req.trace_id, req.rating, req.comment)
    except Exception as exc:
        raise unavailable("Feedback", exc) from None
    if not saved:
        raise HTTPException(status_code=404, detail="The referenced interaction was not found.")
    return {"saved": True}


@app.get("/v1/monitoring")
def monitoring():
    try:
        return snapshot(SETTINGS.db_path)
    except Exception as exc:
        raise unavailable("Monitoring", exc) from None
