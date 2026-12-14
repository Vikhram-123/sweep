"""Calibrate the app's "good outfit" threshold on validation (writes sweep/good_outfit.json).

    python -m compat.calibrate_good

A good outfit = an app-shaped outfit (top + bottom + shoes or dress + shoes, optionally one
outerwear piece) whose bundled-model score is at or above a threshold. The threshold comes from
the validation compatibility outfits cut down to their clothing and kept only when app-shaped:
real Polyvore outfits vs. the dataset's fakes (random same-category swaps). It is the score that
best separates the two (maximum of TPR - FPR, Youden's J), so it is not an arbitrary number.
Test is not used.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import date

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from sweep.compat import CompatModel
from sweep.good import GOOD_PATH

from .baselines import TO_SWEEP
from .data import item_category, load_split
from .embed_items import load_embeddings


def app_shaped(categories: list[str]) -> bool:
    c = Counter(categories)
    core = (c["top"] == 1 and c["bottom"] == 1 and c["dress"] == 0) or (c["dress"] == 1 and c["top"] == c["bottom"] == 0)
    return core and c["shoes"] == 1 and c["outerwear"] <= 1


def main() -> None:
    model = CompatModel.load()
    valid = load_split("valid")
    embs = load_embeddings(["valid"], model.encoder)
    labels, scores = [], []
    for label, items in valid.compat:
        clothes = [i for i in items if item_category(i) in TO_SWEEP]
        cats = [TO_SWEEP[item_category(i)] for i in clothes]
        if app_shaped(cats):
            labels.append(label)
            scores.append(model.outfit_score(np.stack([embs[i] for i in clothes]), cats))
    labels, scores = np.array(labels), np.array(scores)
    fpr, tpr, thr = roc_curve(labels, scores)
    k = int(np.argmax(tpr - fpr))
    t = float(thr[k])
    good = scores >= t
    out = {
        "threshold": t,
        "method": "Youden's J (max TPR - FPR) on app-shaped clothing-only validation outfits, real vs fake",
        "model_run": model.meta.get("run"), "encoder": model.encoder, "calibrated": date.today().isoformat(),
        "n_outfits": int(len(labels)), "n_real": int(labels.sum()),
        "auc": float(roc_auc_score(labels, scores)),
        "real_outfits_good": float(tpr[k]), "fake_outfits_good": float(fpr[k]),
        "precision_at_balanced": float(labels[good].mean()),
        "score_percentiles_real": {p: float(np.percentile(scores[labels == 1], p)) for p in (10, 50, 90)},
        "score_percentiles_fake": {p: float(np.percentile(scores[labels == 0], p)) for p in (10, 50, 90)},
    }
    GOOD_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"good-outfit threshold {t:.4f}: {100 * tpr[k]:.1f}% of real and {100 * fpr[k]:.1f}% of fake "
          f"validation outfits pass (AUC {out['auc']:.3f}, n={len(labels)}) -> {GOOD_PATH}")


if __name__ == "__main__":
    main()
