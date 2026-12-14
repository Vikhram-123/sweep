"""Closet gaps: the one item that would unlock the most new good outfits.

Candidates come from the Polyvore catalog built by compat.build_catalog: ~700 readable kinds of
item ("white sneakers", "navy chinos"), each represented by its most typical catalog items. For
every representative we count the good outfits (sweep.good) it would form with your closet; a
kind's score is the average over its representatives, so one lucky photo can't win. Kinds you
already own (same color and type) are skipped.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .good import GoodOutfit, OutfitIndex

DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "data" / "catalog"
PREFIX = "pv:"  # catalog ids never collide with closet ids


def label(it: dict) -> str:
    return f"{it['color']['name']} {it['subtype']}"


def shopping_link(gap: "Gap") -> str | None:
    """Placeholder for shopping links later. Deliberately returns nothing: no affiliate links."""
    return None


@dataclass
class Catalog:
    items: list[dict]
    vectors: dict[str, np.ndarray]
    groups: list[dict]
    encoder: str
    root: Path

    def thumb(self, item: dict) -> Path:
        return self.root / item["thumb"]


def load_catalog(root: Path | None = None) -> Catalog | None:
    """The catalog from compat.build_catalog (SWEEP_CATALOG overrides the location), or None."""
    root = Path(root or os.environ.get("SWEEP_CATALOG") or DEFAULT_CATALOG)
    p = root / "catalog.npz"
    if not p.exists():
        return None
    with np.load(p) as d:
        items, meta, vecs = json.loads(str(d["items"])), json.loads(str(d["meta"])), d["vectors"].astype(np.float32)
    for it in items:
        it["id"] = PREFIX + it["id"]
    return Catalog(items, {it["id"]: v for it, v in zip(items, vecs)}, meta["groups"], meta["encoder"], Path(root))


@dataclass
class Gap:
    label: str
    category: str
    n_new: float                  # new good outfits, averaged over the kind's representatives
    item: dict                    # the representative shown (most new outfits)
    examples: list[GoodOutfit] = field(default_factory=list)
    catalog_size: int = 0


def find_gaps(index: OutfitIndex, catalog: Catalog, top: int = 5, n_examples: int = 2,
              category: str | None = None, screen: int = 30) -> list[Gap]:
    """The `top` kinds of item that would add the most good outfits (optionally one category).

    Every kind is first scored by its most typical representative; the `screen` best kinds then
    get the rest of their representatives scored too and are ranked by the average."""
    t = index._need_threshold()
    owned = {label(it) for it in index.items}
    reps = [it for it in catalog.items if catalog.groups[it["group"]]["label"] not in owned
            and (category is None or it["category"] == category)]
    if not reps or not len(index):
        return []
    big = index.with_items(reps, {it["id"]: catalog.vectors[it["id"]] for it in reps})
    in_closet = np.array([i in index.pos for i in big.ids])

    def evaluate(it):
        n, ex = 0, []
        for C in big.combos(in_closet, must=big.pos[it["id"]]):
            s = big.score_combos(C)
            good = np.flatnonzero(s >= t)
            n += len(good)
            for j in good[np.argsort(-s[good])[:n_examples]]:
                ex.append(GoodOutfit(tuple(big.ids[k] for k in C[j]), float(s[j])))
        return n, sorted(ex, key=lambda o: -o.score)[:n_examples]

    by_group: dict[int, list[dict]] = {}
    for it in reps:  # catalog order: most typical representative first
        by_group.setdefault(it["group"], []).append(it)
    first = {g: evaluate(its[0]) for g, its in by_group.items()}
    shortlist = sorted(first, key=lambda g: -first[g][0])[:screen]
    gaps = []
    for g in shortlist:
        its = by_group[g]
        res = [first[g]] + [evaluate(it) for it in its[1:]]
        k = int(np.argmax([n for n, _ in res]))
        info = catalog.groups[g]
        gaps.append(Gap(info["label"], info["category"], float(np.mean([n for n, _ in res])), its[k], res[k][1],
                        info["size"]))
    gaps.sort(key=lambda gp: -gp.n_new)
    return [gp for gp in gaps if gp.n_new > 0][:top]
