"""Packing mode: the fewest items that give every day of a trip its own good outfit.

The problem: each "slot" (every day's daytime outfit, plus events such as a dinner) needs a
different outfit that is good (sweep.good), dressy enough for its occasion and warm enough for
the weather. Pack as few items as possible. That is a set-cover problem: picking the fewest
items so every slot is "covered" by some outfit made of them. Solving it exactly means trying
huge numbers of item combinations, so we use the standard greedy method instead:

  1. If the items already packed form another suitable outfit for an uncovered slot, use it
     (it costs nothing to pack).
  2. Otherwise add the outfit that needs the fewest new items, preferring outfits that would suit
     many of the remaining slots, then the best-looking one.
  3. Repeat until every slot has an outfit.

Greedy set cover is known to land close to the best possible answer, and step 1 is where it
saves the most: a few versatile pieces (jeans, white sneakers, a jacket) mix into many outfits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .good import GoodOutfit, OutfitIndex
from .outfits import OCCASIONS, WEATHER, outfit_warmth

MAX_FORMALITY_GAP = 0.8   # mean formality within this of the occasion's target
MAX_WARMTH_GAP = 1.0      # outfit warmth within this of the weather's target
CANDIDATES = 20000        # best good outfits considered


@dataclass
class Slot:
    label: str      # "Day 1", "Dinner 1"
    occasion: str


@dataclass
class PackPlan:
    items: list[str]
    assignments: list[tuple[Slot, GoodOutfit]]
    unmet: list[Slot] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def slots_for(days: int, daily: str = "casual", events: dict[str, int] | None = None) -> list[Slot]:
    out = [Slot(f"Day {d + 1}", daily) for d in range(days)]
    for occ, n in (events or {}).items():
        out += [Slot(f"{occ.capitalize()} {k + 1}", occ) for k in range(n)]
    return out


def suits(items: list[dict], occasion: str, weather: str) -> bool:
    formality = float(np.mean([it["formality"] for it in items]))
    return (abs(formality - OCCASIONS[occasion]) <= MAX_FORMALITY_GAP
            and abs(outfit_warmth(items) - WEATHER[weather]) <= MAX_WARMTH_GAP)


def plan_packing(index: OutfitIndex, slots: list[Slot], weather: str,
                 exclude: frozenset = frozenset()) -> PackPlan:
    by_id = {it["id"]: it for it in index.items}
    good = index.good(exclude=exclude, limit=CANDIDATES)
    occasions = sorted({s.occasion for s in slots})
    fit_occ = {}  # outfit -> occasions it suits
    for o in good:
        its = [by_id[i] for i in o.ids]
        occ = frozenset(oc for oc in occasions if suits(its, oc, weather))
        if occ:
            fit_occ[o] = occ
    n_options = {oc: sum(oc in v for v in fit_occ.values()) for oc in occasions}
    packed: set[str] = set()
    used: set[tuple] = set()
    open_slots = list(slots)
    assignments, unmet = [], []
    while open_slots:
        need = {s.occasion for s in open_slots}
        n_open = {oc: sum(s.occasion == oc for s in open_slots) for oc in need}
        best = None
        for o, occ in fit_occ.items():
            if o.ids in used or not occ & need:
                continue
            # free outfits (already packed) first, then fewest new items, most versatile, best-looking
            key = (len(set(o.ids) - packed), -sum(n_open.get(oc, 0) for oc in occ), -o.score)
            if best is None or key < best[0]:
                best = (key, o, occ & need)
        if best is None:
            unmet += open_slots
            break
        _, o, occ = best
        # give it to the open slot whose occasion has the fewest options overall
        s = min((s for s in open_slots if s.occasion in occ), key=lambda s: n_options[s.occasion])
        assignments.append((s, o))
        used.add(o.ids)
        packed |= set(o.ids)
        open_slots.remove(s)
    plan = PackPlan(sorted(packed, key=lambda i: (by_id[i]["category"], i)), assignments, unmet)
    plan.notes = explain(plan, by_id)
    return plan


def explain(plan: PackPlan, by_id: dict) -> list[str]:
    if not plan.assignments:
        return ["No good outfits fit this trip's occasions and weather."]
    uses = {i: sum(i in o.ids for _, o in plan.assignments) for i in plan.items}
    name = lambda i: f"{by_id[i]['color']['name']} {by_id[i]['subtype']}"
    notes = [f"{len(plan.items)} items make {len(plan.assignments)} different good outfits."]
    stars = sorted((i for i in plan.items if uses[i] > 1), key=lambda i: -uses[i])
    if stars:
        notes.append("Workhorses: " + ", ".join(f"{name(i)} (in {uses[i]} outfits)" for i in stars[:4]) + ".")
    if plan.unmet:
        notes.append("No good outfit for " + ", ".join(s.label for s in plan.unmet)
                     + " in this weather from what's available; consider adding or cleaning items.")
    return notes
