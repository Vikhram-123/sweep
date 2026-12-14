import json

import numpy as np
import pytest

from sweep.gaps import PREFIX, find_gaps, label, load_catalog, shopping_link
from sweep.good import OutfitIndex

from .test_good import closet_model, mid_threshold
from .test_outfits import CLOSET

D = 8


def write_catalog(root, kinds, dim=D, seed=0, reps=2):
    """kinds: [(category, color, subtype)]; each kind gets `reps` random representatives."""
    rng = np.random.default_rng(seed)
    items, vecs, groups = [], [], []
    for g, (cat, color, sub) in enumerate(kinds):
        groups.append({"category": cat, "color": color, "subtype": sub, "label": f"{color} {sub}", "size": 20})
        for r in range(reps):
            iid = f"{g}{r}"
            items.append({"id": iid, "category": cat, "subtype": sub, "group": g, "pattern": "solid", "formality": 2,
                          "warmth": 3, "color": {"name": color}, "thumb": f"thumbs/{iid}.jpg"})
            vecs.append(rng.normal(size=dim))
    root.mkdir(parents=True, exist_ok=True)
    np.savez(root / "catalog.npz", vectors=np.array(vecs, np.float16), items=np.array(json.dumps(items)),
             meta=np.array(json.dumps({"encoder": "enc", "groups": groups})))


KINDS = [("shoes", "white", "sneakers"), ("bottom", "navy", "chinos"), ("top", "white", "t-shirt"),
         ("outerwear", "olive", "bomber jacket"), ("dress", "black", "slip dress")]


def setup(tmp_path):
    write_catalog(tmp_path / "cat", KINDS)
    cat = load_catalog(tmp_path / "cat")
    m = closet_model()
    rng = np.random.default_rng(1)
    emb = {it["id"]: rng.normal(size=D).astype(np.float32) for it in CLOSET}
    t = mid_threshold(np.concatenate([s for _, s in OutfitIndex(CLOSET, emb, m, threshold=0.0).scored()]))
    return cat, OutfitIndex(CLOSET, emb, m, threshold=t)


def test_catalog_loads_with_prefixed_ids(tmp_path):
    cat, _ = setup(tmp_path)
    assert len(cat.items) == 10 and all(it["id"].startswith(PREFIX) for it in cat.items)
    assert cat.vectors[cat.items[0]["id"]].dtype == np.float32 and cat.thumb(cat.items[0]).name == "00.jpg"
    assert load_catalog(tmp_path / "missing") is None


def test_gaps_rank_kinds_by_average_new_good_outfits(tmp_path):
    cat, idx = setup(tmp_path)
    gaps = find_gaps(idx, cat, top=10, screen=10)
    expected = {}
    for g, info in enumerate(cat.groups):
        reps = [it for it in cat.items if it["group"] == g]
        if info["label"] in {label(it) for it in CLOSET}:
            continue
        counts = [idx.with_items([it], {it["id"]: cat.vectors[it["id"]]}).count_good(must=it["id"]) for it in reps]
        expected[info["label"]] = np.mean(counts)
    assert [g.label for g in gaps] == sorted((k for k, v in expected.items() if v > 0), key=lambda k: -expected[k])
    for g in gaps:
        assert g.n_new == pytest.approx(expected[g.label])
        assert all(g.item["id"] in ex.ids for ex in g.examples) and len(g.examples) <= 2
    assert shopping_link(gaps[0]) is None  # placeholder only: no shopping or affiliate links


def test_gaps_skip_owned_kinds_and_filter_by_category(tmp_path):
    cat, idx = setup(tmp_path)
    assert "white sneakers" in {label(it) for it in CLOSET}  # the test closet owns white sneakers
    assert "white sneakers" not in [g.label for g in find_gaps(idx, cat, top=10)]
    assert all(g.category == "bottom" for g in find_gaps(idx, cat, top=10, category="bottom"))
