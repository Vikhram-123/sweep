"""Learned outfit compatibility (pure numpy; weights exported from compat/ by compat.export).

An MLP maps each item's image embedding into a space where items worn together are close.
The outfit score is the mean, over items, of each item's distance to the rest of the outfit:

    pool absent:    plain average over the other items (= mean pairwise distance; Model A)
    pool present:   attention weights softmax(q(item) . k(other) / sqrt(d)), where q/k see the
                    item's MLP output plus an embedding of its Polyvore category

The bundled model is the app-track winner: ZooClaw-FashionSigLIP2 image embeddings, listwise
FITB loss, attention pooling. Polyvore Outfits (disjoint) test AUC 0.935, FITB 71.7% (3 seeds).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(__file__).with_name("compat_model.npz")

# Sweep category -> Polyvore Outfits category (the inverse of compat.baselines.TO_SWEEP).
SWEEP_TO_POLYVORE = {"top": "tops", "bottom": "bottoms", "dress": "all-body", "outerwear": "outerwear",
                     "shoes": "shoes"}


def _normalize(z: np.ndarray) -> np.ndarray:
    return z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-12)


class CompatModel:
    def __init__(self, params):
        f32 = lambda k: np.asarray(params[k], np.float32)
        self.w1, self.b1, self.w2, self.b2 = f32("w1"), f32("b1"), f32("w2"), f32("b2")
        self.normalize = bool(params["normalize"])
        self.score_mean = float(params["score_mean"]) if "score_mean" in params else 0.0
        self.score_std = float(params["score_std"]) if "score_std" in params else 1.0
        self.rules_visual_std = float(params["rules_visual_std"]) if "rules_visual_std" in params else 1.0
        self.meta = json.loads(str(params["meta"])) if "meta" in params else {}
        self.has_pool = "type_emb" in params
        if self.has_pool:
            self.type_emb, self.q_w, self.q_b = f32("type_emb"), f32("q_w"), f32("q_b")
            self.k_w, self.k_b = f32("k_w"), f32("k_b")
            self.attn_scale = self.q_w.shape[0] ** -0.5
            self.type_names = [str(t) for t in params["type_names"]]

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH) -> "CompatModel":
        with np.load(path) as d:
            return cls({k: d[k] for k in d.files})

    @property
    def in_dim(self) -> int:
        return self.w1.shape[1]

    @property
    def encoder(self) -> str:
        """Which image encoder the inputs must come from (see sweep.embed.COMPAT_ENCODERS)."""
        return self.meta.get("encoder", "fashionclip")

    def type_index(self, category: str) -> int:
        """Attention type id for a Sweep category (or a Polyvore one)."""
        return self.type_names.index(SWEEP_TO_POLYVORE.get(category, category))

    def general(self, x: np.ndarray) -> np.ndarray:
        """(n, in_dim) image embeddings -> (n, d) MLP outputs (the attention's input)."""
        h = np.maximum(np.asarray(x, np.float32) @ self.w1.T + self.b1, 0.0)
        return h @ self.w2.T + self.b2

    def embed(self, x: np.ndarray) -> np.ndarray:
        """(n, in_dim) image embeddings -> (n, d) compatibility-space points."""
        g = self.general(x)
        return _normalize(g) if self.normalize else g

    def pair_distances(self, x: np.ndarray) -> np.ndarray:
        z = self.embed(x)
        return np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)

    def attention(self, g: np.ndarray, types) -> np.ndarray:
        """(n, n) weights: row i is item i's softmax over the other items (diagonal 0)."""
        h = g + self.type_emb[np.asarray(types)]
        q, k = h @ self.q_w.T + self.q_b, h @ self.k_w.T + self.k_b
        logits = (q @ k.T) * self.attn_scale
        np.fill_diagonal(logits, -np.inf)
        w = np.exp(logits - logits.max(1, keepdims=True))
        return w / w.sum(1, keepdims=True)

    def outfit_term(self, g: np.ndarray, types=None) -> float:
        """Score from precomputed MLP outputs g (n, d): minus the mean pooled distance."""
        if len(g) < 2:
            return 0.0
        z = _normalize(g) if self.normalize else g
        d = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)
        if self.has_pool:
            if types is None:
                raise ValueError("this model's attention needs each item's category")
            w = self.attention(g, types)
        else:
            w = (1.0 - np.eye(len(g))) / (len(g) - 1)
        return float(-(w * d).sum(1).mean())

    def outfit_score(self, x: np.ndarray, types=None) -> float:
        """Higher = more compatible; 0.0 for fewer than 2 items. `types`: category per item (names
        or type ids), required when the model has attention pooling."""
        if types is not None and len(types) and isinstance(types[0], str):
            types = [self.type_index(t) for t in types]
        return self.outfit_term(self.general(x), types)

    def calibrated(self, score: float) -> float:
        """Model score on the scale of the rule-based visual terms it replaces (z-score * rules std)."""
        return (score - self.score_mean) / self.score_std * self.rules_visual_std


@lru_cache(maxsize=1)
def load_default() -> CompatModel | None:
    return CompatModel.load() if DEFAULT_PATH.exists() else None
