"""Outfit of the day: one pick per day that stays put until you ask for another.

The pick respects laundry (only available items), wear history (no recently worn main pieces)
and today's weather, and is saved in today.json so reopening the app shows the same outfit.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from .outfits import Outfit, generate_outfits
from .wear import core


def load_state(path: Path, day: str, occasion: str, weather: str) -> dict:
    """Today's saved state for this occasion and weather: {'ids', 'skipped', ...}; empty otherwise."""
    if not path.exists():
        return {"ids": [], "skipped": []}
    p = json.loads(path.read_text())
    if (p.get("date"), p.get("occasion"), p.get("weather")) != (day, occasion, weather):
        return {"ids": [], "skipped": []}
    return p


def load_pick(path: Path, day: str, occasion: str, weather: str, items_by_id: dict) -> dict | None:
    """Today's saved pick if it still applies (same day, occasion, weather; items still available)."""
    p = load_state(path, day, occasion, weather)
    return p if p["ids"] and all(i in items_by_id for i in p["ids"]) else None


def skip(path: Path, day: str, occasion: str, weather: str) -> None:
    """'Show me another': remember the current pick as skipped and clear it."""
    p = load_state(path, day, occasion, weather)
    if p["ids"]:
        p = {**p, "skipped": p["skipped"] + [p["ids"]], "ids": []}
        path.write_text(json.dumps(p, indent=2))


def pick(items: list[dict], occasion: str, weather: str, avoid: set[frozenset], skipped: list[list[str]],
         **gen_kwargs) -> Outfit | None:
    """Best outfit for today that isn't a recent repeat or one already skipped today."""
    by_id = {it["id"]: it for it in items}
    skip = {core([by_id[i] for i in ids if i in by_id]) for ids in skipped if any(i in by_id for i in ids)}
    outs = generate_outfits(items, occasion, weather, n=1, avoid_cores=avoid | skip, **gen_kwargs)
    return outs[0] if outs else None


def save_pick(path: Path, outfit: Outfit, occasion: str, weather: str, skipped: list[list[str]],
              day: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"date": day or date.today().isoformat(), "occasion": occasion, "weather": weather,
                                "ids": outfit.ids, "score": outfit.score, "reasons": outfit.reasons,
                                "skipped": skipped}, indent=2))
