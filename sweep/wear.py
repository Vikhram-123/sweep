"""Wear history: what you wore when, and what suggestions should avoid repeating.

An outfit's *core* is its main pieces: top + bottom, or the dress. Shoes and outerwear rotate
freely, so wearing the same jeans and tee with different shoes still counts as a repeat.
"""

from __future__ import annotations

from datetime import date, timedelta

DEFAULT_REPEAT_DAYS = 7


def core(items: list[dict]) -> frozenset[str]:
    """The main pieces of an outfit (top + bottom, or the dress)."""
    main = [it["id"] for it in items if it["category"] in ("top", "bottom", "dress")]
    return frozenset(main or [it["id"] for it in items])


def _day(entry: dict) -> date:
    return date.fromisoformat(entry["date"])


def recent(log: list[dict], days: int, today: date | None = None) -> list[dict]:
    """Entries worn within the last `days` days (today counts; days=0 means none)."""
    today = today or date.today()
    if days <= 0:
        return []
    start = today - timedelta(days=days - 1)
    return [e for e in log if start <= _day(e) <= today]


def avoid_cores(log: list[dict], items_by_id: dict[str, dict], days: int, today: date | None = None) -> set[frozenset]:
    """Cores worn recently; suggestions skip outfits with these main pieces."""
    out = set()
    for e in recent(log, days, today):
        its = [items_by_id[i] for i in e["items"] if i in items_by_id]
        if its:
            out.add(core(its))
    return out


def last_worn(log: list[dict]) -> dict[str, date]:
    """item id -> the most recent day it was worn."""
    out: dict[str, date] = {}
    for e in log:
        d = _day(e)
        for i in e["items"]:
            if i not in out or d > out[i]:
                out[i] = d
    return out


def worn_today(log: list[dict], ids, today: date | None = None) -> bool:
    today = (today or date.today()).isoformat()
    return any(e["date"] == today and set(e["items"]) == set(ids) for e in log)
