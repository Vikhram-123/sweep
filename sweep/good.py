"""What a "good outfit" is, and fast counting of good outfits over a whole closet (pure numpy).

An outfit is top + bottom + shoes or dress + shoes, optionally with one outerwear piece (shoes
are skipped only when the closet has none, like generate_outfits). It is *good* when it has at
least two items and the learned compatibility model scores it at or above the threshold in
good_outfit.json. That threshold is calibrated on validation by compat.calibrate_good: the score
that best separates real Polyvore outfits from the dataset's fakes (Youden's J), so it means
"looks like an outfit people actually put together" rather than an arbitrary cut-off.

OutfitIndex precomputes, once per closet, each item's model features plus the pairwise distance
and attention-logit matrices; scoring any outfit is then lookups and a small softmax, batched over
every combination (about 1 s for a 150-item closet).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .compat import CompatModel, load_default

GOOD_PATH = Path(__file__).with_name("good_outfit.json")
CHUNK = 65536  # outfits scored per numpy batch (bounds memory: CHUNK * 4 * 4 floats per array)


def load_threshold(model: CompatModel | None = None) -> float | None:
    """The calibrated good-outfit score for `model` (the bundled one by default), or None if the
    calibration is missing or was made for a different model."""
    model = model or load_default()
    if model is None or not GOOD_PATH.exists():
        return None
    cal = json.loads(GOOD_PATH.read_text())
    if cal.get("model_run") != model.meta.get("run"):
        return None
    return float(cal["threshold"])


@dataclass(frozen=True)
class GoodOutfit:
    ids: tuple[str, ...]
    score: float


def _grid(*pools) -> np.ndarray:
    """Cartesian product of index arrays -> (M, len(pools))."""
    if any(len(p) == 0 for p in pools):
        return np.zeros((0, len(pools)), np.int64)
    return np.stack(np.meshgrid(*pools, indexing="ij"), -1).reshape(-1, len(pools))


class OutfitIndex:
    def __init__(self, items: list[dict], embeddings: dict[str, np.ndarray],
                 model: CompatModel | None = None, threshold: float | None = None):
        self.model = model or load_default()
        if self.model is None:
            raise ValueError("no compatibility model bundled")
        self.threshold = load_threshold(self.model) if threshold is None else threshold
        self.items = [it for it in items if it["id"] in embeddings and it.get("category") in
                      ("top", "bottom", "dress", "shoes", "outerwear")]
        self.ids = [it["id"] for it in self.items]
        self.embeddings = {i: embeddings[i] for i in self.ids}
        self.pos = {i: k for k, i in enumerate(self.ids)}
        self.cat = np.array([it["category"] for it in self.items])
        n = len(self.items)
        x = np.stack([embeddings[i] for i in self.ids]) if n else np.zeros((0, self.model.in_dim), np.float32)
        g = self.model.general(x)
        z = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-12) if self.model.normalize else g
        z64 = z.astype(np.float64)  # |a-b|^2 = |a|^2 + |b|^2 - 2ab: no (n, n, d) temporary
        sq = (z64 * z64).sum(-1)
        self.D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * z64 @ z64.T, 0)).astype(np.float32)
        np.fill_diagonal(self.D, 0)
        self.L = None
        if self.model.has_pool and n:
            types = [self.model.type_index(c) for c in self.cat]
            h = g + self.model.type_emb[types]
            q, k = h @ self.model.q_w.T + self.model.q_b, h @ self.model.k_w.T + self.model.k_b
            self.L = ((q @ k.T) * self.model.attn_scale).astype(np.float32)
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.items)

    # ---- scoring --------------------------------------------------------------
    def score_combos(self, C: np.ndarray) -> np.ndarray:
        """Model score of each row of item indices C (M, k); same as CompatModel.outfit_score."""
        C = np.asarray(C, np.int64)
        M, k = C.shape
        out = np.zeros(M, np.float32)
        if k < 2:
            return out
        off = ~np.eye(k, dtype=bool)
        for s in range(0, M, CHUNK):
            c = C[s:s + CHUNK]
            d = self.D[c[:, :, None], c[:, None, :]]
            if self.L is None:
                w = np.broadcast_to(off / (k - 1), d.shape)
            else:
                lg = np.where(off, self.L[c[:, :, None], c[:, None, :]], -np.inf)
                w = np.exp(lg - lg.max(-1, keepdims=True))
                w /= w.sum(-1, keepdims=True)
            out[s:s + CHUNK] = -(w * d).sum(-1).mean(-1)
        return out

    # ---- enumeration ----------------------------------------------------------
    def combos(self, allowed: np.ndarray | None = None, must: int | None = None,
               outerwear: bool = True) -> list[np.ndarray]:
        """Every valid outfit as index arrays, grouped by size. `allowed` masks usable items;
        `must` (an index) has to be in each outfit."""
        ok = np.ones(len(self), bool) if allowed is None else allowed.copy()
        if must is not None:
            ok[must] = True
        pool = {c: np.flatnonzero(ok & (self.cat == c)) for c in ("top", "bottom", "dress", "shoes", "outerwear")}
        mc = self.cat[must] if must is not None else None
        if mc is not None:
            pool[mc] = np.array([must])
            if mc == "dress":
                pool["top"] = pool["bottom"] = np.array([], np.int64)
            elif mc in ("top", "bottom"):
                pool["dress"] = np.array([], np.int64)
        shoes = [pool["shoes"]] if len(np.flatnonzero(self.cat == "shoes")) else []
        outers = [None]
        if outerwear or mc == "outerwear":
            outers = [None, pool["outerwear"]] if mc != "outerwear" else [pool["outerwear"]]
        groups = []
        for core in ([pool["top"], pool["bottom"]], [pool["dress"]]):
            for o in outers:
                parts = core + shoes + ([o] if o is not None else [])
                C = _grid(*parts)
                if len(C) and C.shape[1] >= 2:
                    groups.append(C)
        return groups

    def scored(self, exclude: set[str] | frozenset = frozenset(), must: str | None = None,
               outerwear: bool = True) -> list[tuple[np.ndarray, np.ndarray]]:
        """[(combos, scores)] for all outfits without excluded ids (cached per arguments)."""
        key = (frozenset(exclude), must, outerwear)
        if key not in self._cache:
            allowed = np.array([i not in exclude for i in self.ids], bool)
            m = self.pos.get(must) if must is not None else None
            if must is not None and m is None:
                return []
            self._cache[key] = [(C, self.score_combos(C)) for C in self.combos(allowed, m, outerwear)]
            if len(self._cache) > 16:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    # ---- the shared "good outfit" API -------------------------------------------
    def _need_threshold(self) -> float:
        if self.threshold is None:
            raise ValueError("no good-outfit threshold for this model; run python -m compat.calibrate_good")
        return self.threshold

    def count_good(self, exclude=frozenset(), must: str | None = None, outerwear: bool = True) -> int:
        t = self._need_threshold()
        return int(sum((s >= t).sum() for _, s in self.scored(exclude, must, outerwear)))

    def good(self, exclude=frozenset(), must: str | None = None, outerwear: bool = True,
             limit: int | None = None) -> list[GoodOutfit]:
        """Good outfits, best first."""
        t = self._need_threshold()
        out = []
        for C, s in self.scored(exclude, must, outerwear):
            keep = np.flatnonzero(s >= t)
            if limit is not None and len(keep) > limit:
                keep = keep[np.argpartition(-s[keep], limit - 1)[:limit]]
            out += [GoodOutfit(tuple(self.ids[j] for j in C[r]), float(s[r])) for r in keep]
        out.sort(key=lambda o: -o.score)
        return out[:limit] if limit is not None else out

    def good_counts_per_item(self, exclude=frozenset(), outerwear: bool = True) -> dict[str, int]:
        """id -> number of good outfits it appears in."""
        t = self._need_threshold()
        counts = np.zeros(len(self), np.int64)
        for C, s in self.scored(exclude, None, outerwear):
            np.add.at(counts, C[s >= t].ravel(), 1)
        return {i: int(counts[k]) for k, i in enumerate(self.ids) if i not in exclude}

    def with_items(self, extra: list[dict], extra_embeddings: dict[str, np.ndarray]) -> "OutfitIndex":
        """A new index that also contains `extra` items (e.g. something you might buy)."""
        return OutfitIndex(self.items + extra, {**self.embeddings, **extra_embeddings}, self.model, self.threshold)
