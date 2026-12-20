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
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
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


def fetch_headlines(query: str, limit: int = 10) -> dict:
    """Live web search via Google News RSS (no API key). Returns a
    snapshot-shaped dict {fetched_at, query, source, items}.
    Raises on network/parse errors — callers fall back to the saved snapshot."""
    q = urllib.parse.quote_plus(f"{query} when:1d")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ParetoPilot/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read()
    root = ET.fromstring(raw)
    items = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        source_el = item.find("source")
        items.append({
            "title": title,
            "link": (item.findtext("link") or "").strip(),
            "published": (item.findtext("pubDate") or "").strip(),
            "source": (source_el.text or "").strip() if source_el is not None else "",
        })
        if len(items) >= limit:
            break
    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": query,
        "source": "Google News RSS (live)",
        "items": items,
    }
