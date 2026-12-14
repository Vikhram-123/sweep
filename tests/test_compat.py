import json

import numpy as np
import pytest

from sweep.compat import DEFAULT_PATH, SWEEP_TO_POLYVORE, CompatModel
from sweep.outfits import ModelHarmony, generate_outfits, score_outfit

from .test_outfits import BY_ID, CLOSET, outfit

D = 8


def toy_model(**calib):
    """Identity MLP: an item's compatibility point is just its normalised (ReLU'd) embedding."""
    eye = np.eye(D, dtype=np.float32)
    return CompatModel({"w1": eye, "b1": np.zeros(D), "w2": eye, "b2": np.zeros(D), "normalize": True,
                        "score_mean": calib.get("mean", -1.0), "score_std": calib.get("std", 0.5),
                        "rules_visual_std": calib.get("rules_std", 0.4)})


def onehot(k, noise=0.0, seed=0):
    v = np.zeros(D, np.float32)
    v[k] = 1.0
    return v + noise * np.random.default_rng(seed).random(D).astype(np.float32)


def test_forward_matches_manual_computation():
    rng = np.random.default_rng(0)
    p = {"w1": rng.normal(size=(6, D)), "b1": rng.normal(size=6), "w2": rng.normal(size=(4, 6)),
         "b2": rng.normal(size=4), "normalize": True}
    m = CompatModel(p)
    x = rng.normal(size=(3, D)).astype(np.float32)
    h = np.maximum(x @ p["w1"].T + p["b1"], 0) @ p["w2"].T + p["b2"]
    np.testing.assert_allclose(m.embed(x), h / np.linalg.norm(h, axis=1, keepdims=True), rtol=1e-5)
    d = np.linalg.norm(m.embed(x)[0] - m.embed(x)[1])
    assert m.pair_distances(x)[0, 1] == pytest.approx(d, rel=1e-5)


def test_forward_matches_torch():
    torch = pytest.importorskip("torch")
    net = torch.nn.Sequential(torch.nn.Linear(D, 16), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(16, 4)).eval()
    m = CompatModel({"w1": net[0].weight.detach().numpy(), "b1": net[0].bias.detach().numpy(),
                     "w2": net[3].weight.detach().numpy(), "b2": net[3].bias.detach().numpy(), "normalize": True})
    x = np.random.default_rng(1).normal(size=(10, D)).astype(np.float32)
    with torch.no_grad():
        ref = torch.nn.functional.normalize(net(torch.from_numpy(x)), dim=-1).numpy()
    np.testing.assert_allclose(m.embed(x), ref, atol=1e-6)


def test_outfit_score_properties():
    m = toy_model()
    same = np.stack([onehot(0), onehot(0, 0.1), onehot(0, 0.1, 2)])
    mixed = np.stack([onehot(0), onehot(3), onehot(5)])
    assert m.outfit_score(same) > m.outfit_score(mixed)
    assert m.outfit_score(mixed) == pytest.approx(m.outfit_score(mixed[::-1]))  # order doesn't matter
    assert m.outfit_score(mixed[:1]) == 0.0
    assert m.calibrated(m.score_mean) == pytest.approx(0.0)
    assert m.calibrated(m.score_mean + m.score_std) == pytest.approx(m.rules_visual_std)


def test_bundled_weights_load():
    if not DEFAULT_PATH.exists():
        pytest.skip("no exported model")
    m = CompatModel.load()
    assert m.encoder == "zooclaw_fashionsiglip2" and m.in_dim == 768 and m.normalize and m.has_pool
    x = np.ones((3, m.in_dim), np.float32)
    assert m.embed(x).shape == (3, m.w2.shape[0])
    assert np.isfinite(m.outfit_score(x, ["top", "bottom", "shoes"]))
    assert {m.type_index(c) for c in SWEEP_TO_POLYVORE} == {m.type_names.index(t) for t in SWEEP_TO_POLYVORE.values()}
    assert m.meta["test"]["compat_auc"] > 0.9 and m.meta["numpy_valid_auc"] == pytest.approx(m.meta["valid"]["compat_auc"], abs=1e-3)
    assert m.score_std > 0 and m.rules_visual_std > 0
    json.dumps(m.meta)


def test_category_map_is_the_inverse_of_the_training_map():
    baselines = pytest.importorskip("compat.baselines")
    assert {v: k for k, v in baselines.TO_SWEEP.items()} == SWEEP_TO_POLYVORE


def attention_model(seed=0, n_types=11, d=6, a=4):
    rng = np.random.default_rng(seed)
    return CompatModel({"w1": rng.normal(size=(8, D)), "b1": rng.normal(size=8), "w2": rng.normal(size=(d, 8)),
                        "b2": rng.normal(size=d), "normalize": True, "type_emb": rng.normal(size=(n_types, d)),
                        "q_w": rng.normal(size=(a, d)), "q_b": rng.normal(size=a), "k_w": rng.normal(size=(a, d)),
                        "k_b": rng.normal(size=a), "type_names": np.array([f"t{i}" for i in range(n_types)])})


def test_attention_score_matches_the_training_code():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from compat.models import PairwiseMLP
    from compat.outfit_train import AttentionPool, pooled_distance

    m = attention_model()
    net = PairwiseMLP(in_dim=D, hidden=8, out_dim=6, normalize=True).eval()
    pool = AttentionPool(6, 11, 4).eval()
    with torch.no_grad():
        for mod, (w, b) in ((net.net[0], ("w1", "b1")), (net.net[3], ("w2", "b2")), (pool.q, ("q_w", "q_b")),
                            (pool.k, ("k_w", "k_b"))):
            mod.weight.copy_(torch.from_numpy(getattr(m, w))); mod.bias.copy_(torch.from_numpy(getattr(m, b)))
        pool.type_emb.weight.copy_(torch.from_numpy(m.type_emb))
    x = np.random.default_rng(3).normal(size=(5, D)).astype(np.float32)
    types = [0, 3, 3, 7, 10]
    bank = SimpleNamespace(emb=torch.from_numpy(x), types=torch.tensor(types))
    rows = torch.arange(5)[None]
    with torch.no_grad():
        ref = -pooled_distance(net, pool, bank, rows, rows, ~torch.eye(5, dtype=torch.bool)[None], "cpu").mean()
    assert m.outfit_score(x, types) == pytest.approx(float(ref), abs=1e-5)
    assert m.outfit_score(x, ["t0", "t3", "t3", "t7", "t10"]) == pytest.approx(float(ref), abs=1e-5)
    w = m.attention(m.general(x), types)
    assert np.allclose(w.sum(1), 1) and np.allclose(np.diag(w), 0)
    with pytest.raises(ValueError):
        m.outfit_score(x)  # attention needs categories


def test_harmony_uses_categories_with_an_attention_model():
    m = attention_model()
    m.type_names = ["tops", "bottoms", "all-body", "outerwear", "shoes"] + m.type_names[5:]
    emb = {it["id"]: np.random.default_rng(k).normal(size=D).astype(np.float32) for k, it in enumerate(CLOSET)}
    combo = outfit("tee_red", "jeans", "sneakers")
    term, _ = ModelHarmony(m, emb).score(combo)
    x = np.stack([emb[it["id"]] for it in combo])
    assert term == pytest.approx(m.calibrated(m.outfit_score(x, [it["category"] for it in combo])))


def test_product_shot_is_square_white_and_tight():
    from sweep.embed import product_shot

    rgba = np.zeros((40, 100, 4), np.uint8)
    rgba[10:30, 20:60] = (200, 0, 0, 255)  # a 20 x 40 red item in a transparent 40 x 100 crop
    out = product_shot(rgba)
    assert out.shape == (40, 40, 3)                     # square, item fills the longer side
    assert (out[10:30, :] == (200, 0, 0)).all() and (out[:10] == 255).all() and (out[30:] == 255).all()
    full = np.dstack([np.full((30, 30, 3), 7, np.uint8), np.full((30, 30), 255, np.uint8)])
    assert (product_shot(full) == 7).all()             # an opaque square image is unchanged


def test_closet_compat_embeddings(tmp_path):
    from sweep.closet import Closet

    c = Closet(tmp_path)
    c.save_items([{"id": i, "image": f"items/{i}.png"} for i in ("a", "b", "c")])
    c.add_compat_embeddings("enc1", {"a": np.ones(4), "b": np.zeros(4), "gone": np.ones(4)})
    assert set(c.load_compat_embeddings("enc1")) == {"a", "b"}   # ids not in the closet are dropped
    assert c.load_compat_embeddings("enc2") == {}                 # another encoder's vectors are never used
    c.add_compat_embeddings("enc1", {"c": np.full(4, 2.0)})
    assert set(c.load_compat_embeddings("enc1")) == {"a", "b", "c"}
    c.delete_items(["b"])
    assert set(c.load_compat_embeddings("enc1")) == {"a", "c"}
    assert not (tmp_path / "embeddings.npz").exists()             # FashionCLIP store untouched


def _embeddings(groups):
    """Items in the same group get (nearly) the same embedding, i.e. the model thinks they go together."""
    return {iid: onehot(g, 0.05, seed=k) for k, (iid, g) in enumerate(groups.items())}


def test_model_replaces_visual_rules_but_keeps_occasion_and_weather():
    emb = _embeddings({"tee_red": 0, "shorts_floral": 0, "sneakers": 0})
    harmony = ModelHarmony(toy_model(), emb)
    combo = outfit("tee_red", "shorts_floral", "sneakers")
    _, _, rules_br = score_outfit(combo, "formal", "cold")
    _, notes, model_br = score_outfit(combo, "formal", "cold", harmony=harmony)
    assert {"color", "pattern", "contrast"} <= set(rules_br) and not {"color", "pattern", "contrast"} & set(model_br)
    assert model_br["model"] > 0  # all three items sit together in model space
    for k in ("formality", "warmth", "feedback"):
        assert model_br[k] == pytest.approx(rules_br[k])
    assert any("belong together" in n for _, n in notes)


def test_generate_follows_the_model():
    # The model says jeans/white tee/sneakers belong together and everything else is unrelated.
    groups = {it["id"]: 1 + k % (D - 1) for k, it in enumerate(CLOSET)}
    groups.update({"tee_white": 0, "jeans": 0, "sneakers": 0})
    emb = _embeddings(groups)
    best = generate_outfits(CLOSET, "casual", "mild", n=1, scorer="model", embeddings=emb,
                            model=toy_model(), allow_outerwear=False)[0]
    assert set(best.ids) == {"tee_white", "jeans", "sneakers"}
    assert "model" in best.breakdown


def test_items_without_embeddings_are_skipped_and_errors_are_clear():
    emb = {"jeans": onehot(0), "sneakers": onehot(0)}
    term, _ = ModelHarmony(toy_model(), emb).score(outfit("tee_red", "jeans", "sneakers"))
    assert term > 0  # scored on the two items it knows
    assert ModelHarmony(toy_model(), {"jeans": onehot(0)}).score(outfit("tee_red", "jeans"))[0] == 0.0
    with pytest.raises(ValueError):
        generate_outfits(CLOSET, scorer="model", embeddings={}, model=toy_model())
    with pytest.raises(ValueError):
        generate_outfits(CLOSET, scorer="vibes")
