"""Build the closet-gaps catalog from the Polyvore items (writes data/catalog/, kept out of git).

    python -m compat.build_catalog

Every clothing item gets a readable label, "<color> <type>" (e.g. "white sneakers"), from its
color tag and a FashionCLIP zero-shot over the app's subtypes, the same tagging the app's rules
use. Labels with fewer than MIN_GROUP items are dropped. For each label, the REPS items closest
to the label's mean ZooClaw embedding stand in for it (the most typical "white sneakers"); their
ZooClaw vectors and small thumbnails are saved. Two passes per split keep memory low.
"""
from __future__ import annotations

import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .baselines import TO_SWEEP, build_rule_items
from .data import DATA_DIR, item_category
from .embed_items import load_colors, load_embeddings

OUT = Path("data/catalog")
SPLITS = ("train", "valid", "test")
PARQUET = {"train": "train", "valid": "validation", "test": "test"}
MIN_GROUP = 15
REPS = 2
ENCODER = "zooclaw_fashionsiglip2"


def labels_for(split: str) -> dict[str, tuple]:
    """item id -> (category, color name, subtype, pattern, formality, warmth, color dict)."""
    fc = load_embeddings([split])
    ids = [i for i in fc if item_category(i) in TO_SWEEP]
    rule = build_rule_items(ids, fc, load_colors([split]))
    return {i: (it["category"], it["color"]["name"], it["subtype"], it["pattern"], it["formality"], it["warmth"],
                it["color"]) for i, it in rule.items()}


def main() -> None:
    sums, counts, info = defaultdict(lambda: 0.0), defaultdict(int), {}
    for split in SPLITS:  # pass 1: label means
        lab = labels_for(split)
        zc = load_embeddings([split], ENCODER)
        for i, (cat, color, sub, *_rest) in lab.items():
            key = (cat, color, sub)
            sums[key] = sums[key] + zc[i]
            counts[key] += 1
        print(f"{split}: {len(lab):,} clothing items labelled", flush=True)
    keep = {k for k, n in counts.items() if n >= MIN_GROUP}
    means = {k: sums[k] / np.linalg.norm(sums[k]) for k in keep}
    best: dict[tuple, list] = defaultdict(list)  # key -> [(cos, split, id)]
    for split in SPLITS:  # pass 2: the most typical items per label
        lab = labels_for(split)
        zc = load_embeddings([split], ENCODER)
        for i, (cat, color, sub, pat, form, warm, cdict) in lab.items():
            key = (cat, color, sub)
            if key in keep:
                best[key].append((float(zc[i] @ means[key]), split, i))
                best[key] = sorted(best[key], reverse=True)[:REPS]
                info[i] = {"pattern": pat, "formality": form, "warmth": warm, "color": cdict, "vec": zc[i].astype(np.float16)}
    reps = [(k, s, i) for k in sorted(keep) for _, s, i in best[k]]
    info = {i: info[i] for _, _, i in reps}
    groups = sorted(keep)
    gi = {k: n for n, k in enumerate(groups)}
    (OUT / "thumbs").mkdir(parents=True, exist_ok=True)
    import pyarrow.parquet as pq
    from PIL import Image
    want = defaultdict(set)
    for _, s, i in reps:
        want[s].add(i)
    for s, ids in want.items():  # pass 3: thumbnails of the representatives only
        for b in pq.ParquetFile(DATA_DIR / "data" / "disjoint" / f"{PARQUET[s]}.parquet").iter_batches(
                batch_size=1024, columns=["item_id", "image"]):
            for i, d in zip(b.column("item_id").to_pylist(), b.column("image").to_pylist()):
                if i in ids:
                    im = Image.open(io.BytesIO(d["bytes"])).convert("RGB")
                    im.thumbnail((160, 160))
                    im.save(OUT / "thumbs" / f"{i}.jpg", quality=85)
    items = [{"id": i, "category": k[0], "subtype": k[2], "group": gi[k], "pattern": info[i]["pattern"],
              "formality": info[i]["formality"], "warmth": info[i]["warmth"], "color": info[i]["color"],
              "thumb": f"thumbs/{i}.jpg"} for k, _, i in reps]
    meta = {"encoder": ENCODER, "min_group": MIN_GROUP, "reps": REPS,
            "groups": [{"category": k[0], "color": k[1], "subtype": k[2], "label": f"{k[1]} {k[2]}", "size": counts[k]}
                       for k in groups]}
    np.savez(OUT / "catalog.npz", vectors=np.stack([info[i]["vec"] for _, _, i in reps]),
             items=np.array(json.dumps(items)), meta=np.array(json.dumps(meta)))
    print(f"{len(groups)} labels (>= {MIN_GROUP} items each), {len(reps)} representatives -> {OUT}")


if __name__ == "__main__":
    main()
