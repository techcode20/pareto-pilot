"""Local news snapshot support for offline current-events answers.

A local model has no live internet and its training data goes stale, so
"today's news" questions cannot be answered from the model alone. Instead,
`fetch_news.py` (run once, while online) saves headlines to
`data/news_cache.json`; at ask time the routing pipeline injects those
headlines as context and the model answers only from them, naming the
snapshot date. Fully offline at ask time.
"""
import json
import pathlib
from datetime import datetime, timezone
from typing import Optional

DEFAULT_CACHE_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "news_cache.json"
STALE_AFTER_HOURS = 24.0


def snapshot_age_hours(snapshot: Optional[dict], now: Optional[datetime] = None) -> Optional[float]:
    """Age of the snapshot in hours, or None if its timestamp is unusable."""
    if not snapshot:
        return None
    raw = str(snapshot.get("fetched_at", "")).strip()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return round(max(0.0, (now - dt).total_seconds() / 3600), 1)


def is_stale(snapshot: Optional[dict]) -> bool:
    age = snapshot_age_hours(snapshot)
    return age is not None and age > STALE_AFTER_HOURS


def is_news_query(prompt: str) -> bool:
    """True when the prompt asks for current/recent news."""
    t = prompt.lower()
    if "news" in t or "headline" in t:
        return True
    return "today" in t and "happened" in t


def load_snapshot(path=DEFAULT_CACHE_PATH) -> Optional[dict]:
    """Load the saved news snapshot, or None if missing/unusable."""
    try:
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or not data.get("items"):
        return None
    return data


def snapshot_context(snapshot: dict, limit: int = 15) -> str:
    """Format snapshot headlines as prompt context."""
    lines = [
        f"Snapshot fetched at: {snapshot.get('fetched_at', 'unknown')}",
        f"Query: {snapshot.get('query', '')}  Source: {snapshot.get('source', '')}",
        "Headlines:",
    ]
    for i, item in enumerate(snapshot.get("items", [])[:limit], 1):
        title = str(item.get("title", "")).strip()[:200]
        published = str(item.get("published", "")).strip()
        source = str(item.get("source", "")).strip()
        meta = " | ".join(x for x in (published, source) if x)
        lines.append(f"{i}. {title}" + (f" ({meta})" if meta else ""))
    return "\n".join(lines)
