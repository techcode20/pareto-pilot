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
    # Shared implementation in pp.news (also used by the web-search tool).
    from pp.news import fetch_headlines
    return fetch_headlines(query, limit)["items"]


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
