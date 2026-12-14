import itertools
import json
import time

import numpy as np
import pytest

from sweep.compat import CompatModel, load_default
from sweep.good import GOOD_PATH, OutfitIndex, load_threshold

from .test_compat import attention_model
from .test_outfits import CLOSET

D = 8


def closet_model():
    """Toy attention model whose type names include the Polyvore types Sweep maps onto."""
    m = attention_model(seed=4)
    m.type_names = ["tops", "bottoms", "all-body", "outerwear", "shoes"] + m.type_names[5:]
    return m


def embeddings(items, seed=0):
    rng = np.random.default_rng(seed)
    return {it["id"]: rng.normal(size=D).astype(np.float32) for it in items}


def mid_threshold(scores) -> float:
    """A threshold halfway between the two scores around the median, so float noise can't flip a tie."""
    s = np.sort(np.asarray(list(scores)))
    k = len(s) // 2
    return float((s[k - 1] + s[k]) / 2)


def brute_force(items, emb, model, t, exclude=(), must=None):
    """Every valid outfit, scored one at a time with CompatModel.outfit_score."""
    by = {c: [it for it in items if it["category"] == c and it["id"] not in exclude]
          for c in ("top", "bottom", "dress", "shoes", "outerwear")}
    shoes = by["shoes"] if any(it["category"] == "shoes" for it in items) else [None]
    out = []
    for core in [list(p) for p in itertools.product(by["top"], by["bottom"])] + [[d] for d in by["dress"]]:
        for s in shoes:
            for o in [None] + by["outerwear"]:
                combo = core + [x for x in (s, o) if x is not None]
                if len(combo) < 2 or (must and must not in [it["id"] for it in combo]):
                    continue
                score = model.outfit_score(np.stack([emb[it["id"]] for it in combo]), [it["category"] for it in combo])
                out.append((frozenset(it["id"] for it in combo), score))
    return {ids: s for ids, s in out if s >= t}


def test_index_scores_match_the_model_and_counts_match_brute_force():
    m, emb = closet_model(), embeddings(CLOSET)
    scores = sorted(s for _, s in brute_force(CLOSET, emb, m, -np.inf).items())
    t = mid_threshold(scores)  # about half the outfits are "good"
    idx = OutfitIndex(CLOSET, emb, m, threshold=t)
    for C, s in idx.scored():
        for row, sc in zip(C[:20], s[:20]):
            combo = [idx.items[j] for j in row]
            ref = m.outfit_score(np.stack([emb[it["id"]] for it in combo]), [it["category"] for it in combo])
            assert sc == pytest.approx(ref, abs=1e-5)
    expected = brute_force(CLOSET, emb, m, t)
    assert idx.count_good() == len(expected) > 0
    assert {frozenset(o.ids) for o in idx.good()} == set(expected)
    best = idx.good(limit=3)
    assert [o.score for o in best] == sorted((o.score for o in best), reverse=True)
    assert best[0].score == pytest.approx(max(expected.values()), abs=1e-5)


def test_exclude_must_and_per_item_counts():
    m, emb = closet_model(), embeddings(CLOSET, seed=1)
    t = mid_threshold(brute_force(CLOSET, emb, m, -np.inf).values())
    idx = OutfitIndex(CLOSET, emb, m, threshold=t)
    assert idx.count_good(exclude={"jeans"}) == len(brute_force(CLOSET, emb, m, t, exclude={"jeans"}))
    assert idx.count_good(must="jeans") == len(brute_force(CLOSET, emb, m, t, must="jeans"))
    assert all("jeans" in o.ids for o in idx.good(must="jeans"))
    counts = idx.good_counts_per_item()
    assert counts["jeans"] == idx.count_good(must="jeans")
    assert sum(counts.values()) == sum(len(o.ids) for o in idx.good())
    assert "jeans" not in idx.good_counts_per_item(exclude={"jeans"})


def test_with_items_adds_a_candidate():
    m, emb = closet_model(), embeddings(CLOSET, seed=2)
    t = mid_threshold(brute_force(CLOSET, emb, m, -np.inf).values())
    idx = OutfitIndex(CLOSET, emb, m, threshold=t)
    new = {"id": "new_top", "category": "top"}
    bigger = idx.with_items([new], {"new_top": np.ones(D, np.float32)})
    assert len(bigger) == len(idx) + 1
    assert bigger.count_good() == idx.count_good() + bigger.count_good(must="new_top")
    assert idx.count_good(must="new_top") == 0  # the original index is unchanged


def test_needs_a_threshold():
    idx = OutfitIndex(CLOSET, embeddings(CLOSET), closet_model(), threshold=None)
    idx.threshold = None
    with pytest.raises(ValueError, match="calibrate_good"):
        idx.count_good()


def test_bundled_threshold_matches_the_bundled_model():
    if load_default() is None or not GOOD_PATH.exists():
        pytest.skip("no bundled model")
    cal = json.loads(GOOD_PATH.read_text())
    assert load_threshold() == pytest.approx(cal["threshold"])
    assert cal["real_outfits_good"] > cal["fake_outfits_good"] + 0.4  # it really separates
    other = CompatModel.load()
    other.meta = {**other.meta, "run": "some_other_run"}
    assert load_threshold(other) is None  # never apply a threshold to a model it wasn't made for


def test_150_item_closet_is_fast():
    model = load_default()
    if model is None:
        pytest.skip("no bundled model")
    rng = np.random.default_rng(0)
    plan = {"top": 50, "bottom": 35, "shoes": 25, "outerwear": 25, "dress": 15}
    items = [{"id": f"{c}{k}", "category": c} for c, n in plan.items() for k in range(n)]
    emb = {it["id"]: (v := rng.normal(size=model.in_dim).astype(np.float32)) / np.linalg.norm(v) for it in items}
    t0 = time.time()
    idx = OutfitIndex(items, emb, model, threshold=-1.19)
    n = idx.count_good()
    first = time.time() - t0
    t1 = time.time()
    idx.count_good()
    again = time.time() - t1
    total = sum(len(C) for C, _ in idx.scored())
    assert total == (50 * 35 + 15) * 25 * 26 and 0 <= n <= total
    assert first < 10 and again < 0.5, (first, again)  # cached second time
