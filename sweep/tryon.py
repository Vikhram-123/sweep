"""'Will this go with my closet?': judge an item you're thinking of buying from one photo.

A store photo or a screenshot of a product page goes through the scan pipeline's steps for a single
image: detect the garment (product shots may fill the frame, so large boxes are allowed), cut it
out, tag it with FashionCLIP, and embed it with the outfit model's encoder. Then count the good
outfits it would make with your closet (sweep.good) and compare with what a typical item of the
same category in your closet makes. Nothing is saved until add_to_closet ("I bought it").
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from .closet import LOCK, Closet
from .detect import filter_detections
from .good import GoodOutfit, OutfitIndex
from .segment import clean_mask, make_cutout, on_white
from .tagging import choose_category, tag_item
from .taxonomy import label_to_category

SIMILAR_COSINE = 0.9  # FashionCLIP cosine above which two same-category items look alike


@dataclass
class Candidate:
    item: dict
    cutout: np.ndarray            # RGBA
    vec: np.ndarray               # FashionCLIP (tagging / look-alikes)
    compat_vec: np.ndarray | None  # the outfit model's encoder
    detected: bool                # False: no garment found, the whole photo was used


@dataclass
class Verdict:
    label: str                    # great | okay | skip
    n_good: int
    typical: float | None         # median good outfits per closet item of the same category
    best: list[GoodOutfit] = field(default_factory=list)
    reason: str = ""
    similar: list[tuple[str, float]] = field(default_factory=list)


def find_item(image: np.ndarray, detector, segmenter) -> tuple[np.ndarray, str, bool]:
    """(RGBA cutout, detector label, detected?) for the main garment in a photo."""
    raw = detector.detect([image])[0]
    kept = filter_detections(raw, image.shape, min_area_frac=0.02, max_area_frac=1.01)
    if not kept:
        return np.dstack([image, np.full(image.shape[:2], 255, np.uint8)]), "", False
    h, w = image.shape[:2]
    det, _ = max(kept, key=lambda dc: dc[0].score * (dc[0].box[2] - dc[0].box[0]) * (dc[0].box[3] - dc[0].box[1]) / (w * h))
    mask = clean_mask(segmenter.segment(image, [det.box])[0], det.box)
    return make_cutout(image, mask, det.box), det.label, True


def analyze_photo(image: np.ndarray, detector, segmenter, embedder, compat_embedder=None) -> Candidate:
    from .scan import compat_embed_cutouts

    cutout, label, detected = find_item(image, detector, segmenter)
    vec = embedder.embed_images([on_white(cutout)])[0]
    hint = label_to_category(label) if label else None
    category = choose_category({hint: 1.0} if hint else {}, vec, embedder)
    tags = tag_item(category, vec, cutout, [label] if label else [], embedder)
    item = {"id": uuid.uuid4().hex[:8], "category": category, **tags}
    compat_vec = None
    if compat_embedder is not None:
        compat_vec = compat_embed_cutouts({item["id"]: cutout}, compat_embedder)[item["id"]]
    return Candidate(item, cutout, vec, compat_vec, detected)


def verdict(n: int, typical: float | None, category: str) -> tuple[str, str]:
    """great / okay / skip, judged against what your other items of this category do."""
    noun = f"{category}s" if category != "shoes" else "pairs of shoes"
    if n == 0:
        return "skip", "It doesn't make a single good outfit with your closet."
    if typical is None:
        return ("great" if n >= 5 else "okay"), f"You have no {noun} yet; it makes {n} good outfits."
    if n >= max(3, typical):
        return "great", f"{n} good outfits, at least as many as your typical {category} ({typical:.0f})."
    if n < typical / 3:
        return "skip", f"Only {n} good outfits; your typical {category} makes {typical:.0f}."
    return "okay", f"{n} good outfits; your typical {category} makes {typical:.0f}."


def evaluate(index: OutfitIndex, cand: Candidate, closet_vecs: dict[str, np.ndarray] | None = None,
             items_by_id: dict[str, dict] | None = None) -> Verdict:
    """How the candidate fits the closet in `index` (which should not contain it)."""
    cid, cat = cand.item["id"], cand.item["category"]
    bigger = index.with_items([cand.item], {cid: cand.compat_vec})
    n = bigger.count_good(must=cid)
    per_item = index.good_counts_per_item()
    same = [c for i, c in per_item.items() if index.items[index.pos[i]]["category"] == cat]
    typical = float(np.median(same)) if same else None
    label, reason = verdict(n, typical, cat)
    similar = []
    if closet_vecs and items_by_id:
        for i, v in closet_vecs.items():
            if i in items_by_id and items_by_id[i]["category"] == cat:
                cos = float(np.dot(v, cand.vec) / (np.linalg.norm(v) * np.linalg.norm(cand.vec) + 1e-9))
                if cos >= SIMILAR_COSINE:
                    similar.append((i, cos))
        similar.sort(key=lambda x: -x[1])
    return Verdict(label, n, typical, bigger.good(must=cid, limit=3), reason, similar)


def add_to_closet(closet: Closet, cand: Candidate, compat_encoder: str | None) -> str:
    """'I bought it': save the cutout, thumbnail, tags and both embeddings like a scanned item."""
    import cv2

    from .scan import _bgr, _thumb

    item_id = cand.item["id"]
    closet.items_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(closet.items_dir / f"{item_id}.png"), _bgr(cand.cutout))
    cv2.imwrite(str(closet.items_dir / f"{item_id}_thumb.jpg"), _bgr(_thumb(cand.cutout)), [cv2.IMWRITE_JPEG_QUALITY, 88])
    item = {**cand.item, "image": f"items/{item_id}.png", "thumb": f"items/{item_id}_thumb.jpg", "n_detections": 1,
            "source": {"photo": True}, "added_at": time.time(), "user_edited": False}
    with LOCK:
        closet.save_items(closet.load_items() + [item])
        ids_e, vecs = closet.load_embeddings()
        closet.save_embeddings(ids_e + [item_id], np.vstack([vecs, cand.vec]) if len(vecs) else cand.vec[None])
        if cand.compat_vec is not None and compat_encoder:
            closet.add_compat_embeddings(compat_encoder, {item_id: cand.compat_vec})
    return item_id
