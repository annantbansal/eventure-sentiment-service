# backend/database.py
import os
from bson import ObjectId
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

_client = None   # one shared client for the whole app (it manages its own pool)

def get_db():
    global _client
    if _client is None:
        url = os.getenv("MONGODB_URL")
        if not url:
            raise RuntimeError("MONGODB_URL is not set. Copy .env.example to .env and fill it in.")
        _client = MongoClient(url, serverSelectionTimeoutMS=5000)
    # uses the database named in the URL; falls back to MONGODB_DB
    return _client.get_default_database(default=os.getenv("MONGODB_DB", "eventure"))

def _event_id_candidates(event_id: str) -> list:
    """eventId may be stored as a plain string OR as an ObjectId depending on
    how the Node backend saves it. Match both."""
    ids = [event_id]
    if ObjectId.is_valid(event_id):
        ids.append(ObjectId(event_id))
    return ids

def _clean_rating(value) -> int:
    try:
        return min(5, max(1, int(value)))
    except (TypeError, ValueError):
        return 3

def get_feedbacks_for_event(event_id: str) -> list:
    """
    Fetch all feedbacks for an event from MongoDB.
    Returns list of { comment, rating }
    """
    db        = get_db()
    feedbacks = db.feedbacks.find(
        {"eventId": {"$in": _event_id_candidates(event_id)}},
        {"comment": 1, "rating": 1}
    )
    return [
        {
            "comment": (f.get("comment") or "").strip(),
            "rating":  _clean_rating(f.get("rating", 3))
        }
        for f in feedbacks
    ]

def get_all_events() -> list:
    """
    Fetch all events for the dropdown selector.
    """
    db     = get_db()
    events = db.events.find({}, {"_id": 1, "title": 1})
    return [
        {
            "id":    str(e["_id"]),
            "title": e.get("title", "Untitled Event")
        }
        for e in events
    ]
