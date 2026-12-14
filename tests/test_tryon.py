import numpy as np
import pytest

from sweep.closet import Closet
from sweep.good import OutfitIndex
from sweep.tryon import Candidate, add_to_closet, analyze_photo, evaluate, find_item, verdict

from .conftest import FakeDetector, FakeEmbedder, FakeSegmenter, panorama
from .test_compat import attention_model
from .test_outfits import CLOSET


def photo_of_jeans():
    return np.ascontiguousarray(panorama()[60:600, 600:920])  # one garment, filling most of the frame


def test_finds_and_tags_the_item_in_a_photo():
    cand = analyze_photo(photo_of_jeans(), FakeDetector(), FakeSegmenter(), FakeEmbedder(), FakeEmbedder())
    assert cand.detected and cand.item["category"] == "bottom"
    assert cand.cutout.shape[2] == 4 and cand.cutout[..., 3].mean() > 100
    assert cand.compat_vec.shape == (64,) and cand.vec.shape == (64,)
    assert {"color", "subtype", "pattern", "formality", "warmth"} <= set(cand.item)


def test_no_garment_found_uses_the_whole_photo():
    wall = np.full((300, 200, 3), 205, np.uint8)
    cutout, label, detected = find_item(wall, FakeDetector(), FakeSegmenter())
    assert not detected and label == "" and cutout.shape == (300, 200, 4) and (cutout[..., 3] == 255).all()


def test_verdict_rules():
    assert verdict(0, 12, "top")[0] == "skip"
    assert verdict(2, 12, "top")[0] == "skip"     # under a third of a typical top
    assert verdict(6, 12, "top")[0] == "okay"
    assert verdict(12, 12, "top")[0] == "great"
    assert verdict(2, 1, "top")[0] == "okay"      # beats typical but fewer than 3 outfits
    assert verdict(6, None, "dress")[0] == "great" and verdict(2, None, "dress")[0] == "okay"


def toy(in_dim=64):
    m = attention_model(seed=5)
    rng = np.random.default_rng(6)
    m.w1 = rng.normal(size=(8, in_dim)).astype(np.float32)
    m.type_names = ["tops", "bottoms", "all-body", "outerwear", "shoes"] + m.type_names[5:]
    return m


def test_evaluate_counts_new_good_outfits_and_flags_look_alikes():
    m = toy()
    rng = np.random.default_rng(0)
    emb = {it["id"]: rng.normal(size=64).astype(np.float32) for it in CLOSET}
    base = OutfitIndex(CLOSET, emb, m, threshold=-np.inf)
    t = float(np.median(np.concatenate([s for _, s in base.scored()])))
    idx = OutfitIndex(CLOSET, emb, m, threshold=t)
    vec = rng.normal(size=64).astype(np.float32)
    cand = Candidate({"id": "cand", "category": "bottom", "color": {"name": "navy"}, "subtype": "chinos"},
                     np.zeros((4, 4, 4), np.uint8), vec, rng.normal(size=64).astype(np.float32), True)
    v = evaluate(idx, cand, {"jeans": vec * 2, "tee_red": vec}, {it["id"]: it for it in CLOSET})
    bigger = idx.with_items([cand.item], {"cand": cand.compat_vec})
    assert v.n_good == bigger.count_good(must="cand")
    assert all("cand" in o.ids for o in v.best) and len(v.best) == min(3, v.n_good)
    bottoms = [c for i, c in idx.good_counts_per_item().items() if i in ("jeans", "chinos", "trousers", "shorts_floral")]
    assert v.typical == pytest.approx(np.median(bottoms))
    assert [i for i, _ in v.similar] == ["jeans"]  # same category and same direction; the tee isn't a bottom
    assert idx.count_good(must="cand") == 0           # the closet index itself is untouched


def test_i_bought_it_adds_the_item_like_a_scan(tmp_path):
    c = Closet(tmp_path)
    cand = analyze_photo(photo_of_jeans(), FakeDetector(), FakeSegmenter(), FakeEmbedder(), FakeEmbedder())
    assert c.load_items() == []  # analysing saves nothing
    item_id = add_to_closet(c, cand, "enc")
    (it,) = c.load_items()
    assert it["id"] == item_id and (c.root / it["image"]).exists() and (c.root / it["thumb"]).exists()
    assert c.load_embeddings()[0] == [item_id] and set(c.load_compat_embeddings("enc")) == {item_id}
