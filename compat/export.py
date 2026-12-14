"""Export a trained model to numpy for the app (sweep/compat.py runs it without torch).

    python -m compat.export app_listwise_attn_zooclaw_fashionsiglip2_seed2 --out sweep/compat_model.npz

Handles pairwise Model A runs (triplet/InfoNCE) and outfit-level runs with a pairwise projection
(listwise loss, mean or attention pooling). Besides the weights, stores a calibration computed on
*clothing-only* validation outfits (what the app scores): mean/std of the model's outfit score, and
the std of the old rule-based visual terms (color + pattern + contrast), so sweep.outfits can put
the model on the rules' scale.

Checks before writing: the numpy forward pass matches torch on real validation outfits, and the
numpy model reproduces the run's recorded validation AUC.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from sweep.outfits import score_outfit

from .baselines import TO_SWEEP, build_rule_items
from .data import item_category, load_split
from .embed_items import load_colors, load_embeddings
from .evaluate import RUNS_DIR


def _weights(ck: dict) -> tuple[dict, dict]:
    """numpy params and the config, for either checkpoint layout."""
    cfg = ck["config"]
    if cfg["model"] == "pairwise":
        sd, pool = ck["state_dict"], None
    elif cfg["model"] == "outfit" and cfg.get("projection_model", "pairwise") == "pairwise":
        sd, pool = ck["model"], ck["pool"]
    else:
        raise SystemExit("only pairwise projections are exported; the app has no Polyvore type pairs")
    p = {"w1": sd["net.0.weight"], "b1": sd["net.0.bias"], "w2": sd["net.3.weight"], "b2": sd["net.3.bias"]}
    if pool is not None:
        p.update(type_emb=pool["type_emb.weight"], q_w=pool["q.weight"], q_b=pool["q.bias"],
                 k_w=pool["k.weight"], k_b=pool["k.bias"])
    p = {k: v.numpy() for k, v in p.items()}
    if pool is not None:
        p["type_names"] = np.array(ck["type_names"])
    return p, cfg


def _torch_outfit_scores(ck: dict, outfits: list[list[str]], embs: dict, type_names: list[str]) -> np.ndarray:
    """Reference scores from the training code's own pooled_distance (as in evaluate_outfit_model)."""
    from .models import build_model
    from .outfit_train import AttentionPool, pooled_distance

    cfg = ck["config"]
    in_dim = ck["model"]["net.0.weight"].shape[1]
    model = build_model({**cfg, "model": cfg.get("projection_model", "pairwise"), "in_dim": in_dim}, len(type_names))
    model.load_state_dict(ck["model"])
    pool = None
    if ck["pool"] is not None:
        pool = AttentionPool(cfg["out_dim"], len(type_names), cfg.get("attn_dim", 32))
        pool.load_state_dict(ck["pool"])
        pool.eval()
    model.eval()
    ids = sorted({i for o in outfits for i in o})
    row = {i: k for k, i in enumerate(ids)}
    bank = SimpleNamespace(emb=torch.from_numpy(np.stack([embs[i] for i in ids])),
                           types=torch.tensor([type_names.index(item_category(i)) for i in ids]))
    out = []
    with torch.no_grad():
        for o in outfits:
            r = torch.tensor([[row[i] for i in o]])
            mask = ~torch.eye(len(o), dtype=torch.bool)[None]
            out.append(float(-pooled_distance(model, pool, bank, r, r, mask, "cpu").mean()))
    return np.array(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", type=Path, default=Path("sweep/compat_model.npz"))
    args = ap.parse_args(argv)

    from sweep.compat import CompatModel

    ck = torch.load(RUNS_DIR / args.run / "model.pt", weights_only=False, map_location="cpu")
    weights, cfg = _weights(ck)
    encoder = cfg.get("encoder", "fashionclip")
    if cfg.get("features", "image") != "image":
        raise SystemExit("only image-only models can run in the app (scanned items have no titles)")
    model = CompatModel({**weights, "normalize": np.array(cfg["normalize"])})
    type_names = [str(t) for t in weights.get("type_names", [])]
    types_of = (lambda items: [type_names.index(item_category(i)) for i in items]) if model.has_pool \
        else (lambda items: None)

    valid = load_split("valid")
    embs = load_embeddings(["valid"], encoder)

    # 1. numpy vs torch on real validation outfits (outfit-level runs; Model A runs have their own test)
    err = None
    if cfg["model"] == "outfit":
        sample = [items for _, items in valid.compat[:200]]
        ref = _torch_outfit_scores(ck, sample, embs, type_names)
        got = np.array([model.outfit_score(np.stack([embs[i] for i in o]), types_of(o)) for o in sample])
        err = float(np.abs(got - ref).max())
        assert err < 1e-4, f"numpy outfit scores disagree with torch: {err}"

    # 2. numpy reproduces the recorded validation AUC (full outfits, every category)
    scores = [model.outfit_score(np.stack([embs[i] for i in items]), types_of(items)) for _, items in valid.compat]
    auc = float(roc_auc_score([label for label, _ in valid.compat], scores))
    metrics = {s: json.loads((RUNS_DIR / args.run / f"metrics_{s}.json").read_text()) for s in ("valid", "test")}
    assert abs(auc - metrics["valid"]["compat_auc"]) < 1e-3, (auc, metrics["valid"]["compat_auc"])

    # 3. calibration on clothing-only validation outfits (rule items use FashionCLIP, like the app)
    rule_items = build_rule_items(valid.item_ids, load_embeddings(["valid"]), load_colors(["valid"]))
    m_scores, r_scores = [], []
    for _, items in valid.compat:
        clothes = [i for i in items if item_category(i) in TO_SWEEP]
        if len(clothes) < 2:
            continue
        m_scores.append(model.outfit_score(np.stack([embs[i] for i in clothes]), types_of(clothes)))
        _, _, br = score_outfit([rule_items[i] for i in clothes], occasion=None, weather=None)
        r_scores.append(br["color"] + br["pattern"] + br["contrast"])

    meta = {"run": args.run, "exported": date.today().isoformat(), "encoder": encoder,
            "config": cfg, "valid": metrics["valid"], "test": metrics["test"], "numpy_valid_auc": auc,
            "calibration_outfits": len(m_scores), "max_abs_err_vs_torch": err}
    np.savez(args.out, **weights, normalize=np.array(cfg["normalize"]),
             score_mean=np.array(np.mean(m_scores)), score_std=np.array(np.std(m_scores)),
             rules_visual_std=np.array(np.std(r_scores)), meta=np.array(json.dumps(meta)))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e3:.0f} kB), encoder {encoder}, "
          f"attention {'yes' if model.has_pool else 'no'}: numpy valid AUC {auc:.4f} "
          f"(recorded {metrics['valid']['compat_auc']:.4f}), max |numpy - torch| = {err}, "
          f"{len(m_scores)} calibration outfits, model score {np.mean(m_scores):.3f} ± {np.std(m_scores):.3f}, "
          f"rules visual std {np.std(r_scores):.3f}")


if __name__ == "__main__":
    main()
