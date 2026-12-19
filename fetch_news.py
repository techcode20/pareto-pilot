"""Download a news snapshot to data/news_cache.json for offline asking.

Run this ONCE while you have internet (and again whenever you want fresher
headlines):

    python fetch_news.py                 # Chennai headlines (default)
    python fetch_news.py --query "India cricket"
    python fetch_news.py --query "Chennai weather" --limit 10

Afterwards, Ask answers news questions offline from this snapshot and
states its date. No internet is needed at ask time.
"""
import argparse
import json
import pathlib
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))


def fetch_rss(query: str, limit: int) -> list[dict]:
    # Google News RSS search feed: no API key needed, supports when:1d etc.
    q = urllib.parse.quote_plus(f"{query} when:1d")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ParetoPilot/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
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
    return items


def main():
    ap = argparse.ArgumentParser(description="Save a local news snapshot for offline Ask")
    ap.add_argument("--query", default="Chennai", help="News search query (default: Chennai)")
    ap.add_argument("--limit", type=int, default=15, help="Max headlines to save")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent / "data" / "news_cache.json"),
                    help="Snapshot output path")
    args = ap.parse_args()

    items = fetch_rss(args.query, args.limit)
    if not items:
        print("No headlines returned — check your internet connection / query.")
        sys.exit(1)

    snapshot = {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": args.query,
        "source": "Google News RSS",
        "items": items,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(items)} headlines -> {out}")
    for it in items[:5]:
        print(f"  - {it['published'][:25]:25s} {it['title'][:90]}")


if __name__ == "__main__":
    main()
