# backend/main.py
import hashlib
import json
import logging
import os
import threading
import time
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pipeline import run_full_analysis
from database import get_feedbacks_for_event, get_all_events

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("eventure")

app = FastAPI(title="Eventure Sentiment Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)

# ─── Result cache ─────────────────────────────────────────────
# The same feedbacks always give the same analysis, and BART makes it slow
# (30-60 s on CPU), so remember recent results instead of recomputing.

CACHE_TTL = 600     # seconds
CACHE_MAX = 50      # entries
_cache: dict = {}
_cache_lock = threading.Lock()

def analyze_cached(feedbacks: list) -> dict:
    key = hashlib.sha256(json.dumps(feedbacks, sort_keys=True).encode()).hexdigest()
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_TTL:
            return hit[1]
    result = run_full_analysis(feedbacks)
    with _cache_lock:
        if len(_cache) >= CACHE_MAX:
            _cache.pop(min(_cache, key=lambda k: _cache[k][0]))
        _cache[key] = (now, result)
    return result

# ─── Request Models ───────────────────────────────────────────

MAX_FEEDBACKS = 200     # protects the CPU (BART runs on every request)
MAX_COMMENT_LEN = 2000

class FeedbackItem(BaseModel):
    comment: str = Field(default="", max_length=MAX_COMMENT_LEN)
    rating:  int = Field(ge=1, le=5)

class ManualRequest(BaseModel):
    feedbacks: list[FeedbackItem] = Field(min_length=1, max_length=MAX_FEEDBACKS)

# ─── Routes ───────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "eventure-sentiment"}

@app.get("/events")
def list_events():
    """Get all events from MongoDB for dropdown"""
    try:
        return {"success": True, "events": get_all_events()}
    except Exception:
        logger.exception("request failed")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/analyze/event/{event_id}")
def analyze_event(event_id: str):
    """Fetch feedbacks from MongoDB and analyze"""
    try:
        feedbacks = get_feedbacks_for_event(event_id)
        if not feedbacks:
            raise HTTPException(
                status_code=404,
                detail="No feedback found for this event"
            )
        feedbacks = feedbacks[:MAX_FEEDBACKS]   # same cap as manual input
        result = analyze_cached(feedbacks)
        return {"success": True, "event_id": event_id, **result}
    except HTTPException:
        raise
    except Exception:
        logger.exception("request failed")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/analyze/manual")
def analyze_manual(req: ManualRequest):
    """Analyze manually entered feedbacks"""
    try:
        feedbacks = [{"comment": f.comment, "rating": f.rating} for f in req.feedbacks]
        result    = analyze_cached(feedbacks)
        return {"success": True, **result}
    except Exception:
        logger.exception("request failed")
        raise HTTPException(status_code=500, detail="Internal server error")