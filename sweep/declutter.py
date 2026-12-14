"""Rarely worn / declutter: items you don't wear and items that hardly make good outfits.

Two signals per item:
  * worn: days since you last tapped "I wore this" with it (never worn: days since it was added)
  * useful: how many good outfits (sweep.good) it's in, versus the median for its category

Suggestions (nothing is ever deleted; you decide):
  * keep:   worn within the window, or it's in plenty of good outfits (then: try wearing it)
  * resell: not worn and few good outfits, and it's the kind of thing that resells (outerwear,
            shoes, dresses, or dressier pieces)
  * donate: not worn and few good outfits otherwise
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .wear import last_worn

RESELLABLE = {"outerwear", "shoes", "dress"}
FEW = 0.25  # "few good outfits": under a quarter of the category's median


@dataclass
class Review:
    item: dict
    days_unworn: int | None      # None: never worn and no date added
    never_worn: bool
    n_good: int
    typical: float
    suggestion: str              # keep | resell | donate
    reason: str


def review(items: list[dict], wear_log: list[dict], good_counts: dict[str, int], days: int,
           today: date | None = None) -> list[Review]:
    """Items not worn within `days` or in few/no good outfits, most actionable first."""
    today = today or date.today()
    worn = last_worn(wear_log)
    by_cat: dict[str, list[int]] = {}
    for it in items:
        if it["id"] in good_counts:
            by_cat.setdefault(it["category"], []).append(good_counts[it["id"]])
    out = []
    for it in items:
        n = good_counts.get(it["id"], 0)
        typical = float(np.median(by_cat.get(it["category"], [0])))
        if it["id"] in worn:
            unworn, never = (today - worn[it["id"]]).days, False
        elif it.get("added_at"):
            unworn, never = (today - date.fromtimestamp(it["added_at"])).days, True
        else:
            unworn, never = None, True
        stale = unworn is not None and unworn >= days
        few = n == 0 or n < FEW * typical
        if not stale and not few:
            continue
        when = ("never worn" + (f" in the {unworn} days you've had it" if unworn is not None else "")) if never \
            else f"last worn {unworn} days ago"
        outfits = "in no good outfits" if n == 0 else f"in {n} good outfits (typical {it['category']}: {typical:.0f})"
        if stale and few:
            sug = "resell" if it["category"] in RESELLABLE or (it.get("formality") or 0) >= 3.5 else "donate"
            reason = f"{when.capitalize()} and {outfits}."
        elif stale:
            sug, reason = "keep", f"{when.capitalize()}, but it's {outfits}. Try wearing it."
        else:
            sug, reason = "keep", f"You do wear it ({when}), it just pairs with little: {outfits}."
        out.append(Review(it, unworn, never, n, typical, sug, reason))
    order = {"donate": 0, "resell": 1, "keep": 2}
    out.sort(key=lambda r: (order[r.suggestion], r.n_good, -(r.days_unworn or 0)))
    return out
