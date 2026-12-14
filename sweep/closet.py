"""Closet storage: items.json, embeddings.npz, item images, feedback.json.

Layout of a closet folder:
    items.json            list of item dicts
    embeddings.npz        ids + FashionCLIP vectors (tagging, and deduping new scans against the closet)
    compat_embeddings.npz ids + vectors from the outfit model's encoder (ZooClaw-FashionSigLIP2)
    items/<id>.png        best RGBA cutout
    items/<id>_thumb.jpg  small thumbnail on white for the phone UI
    feedback.json         outfit thumbs up/down
    wear_log.json         outfits worn, by date
    settings.json         app settings (repeat window, city, ...)
    debug/<scan_id>/      frames/ detections/ masks/ clusters/ for each scan

No torch imports: the app imports this on every page load.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

# One process-wide lock: the Streamlit app edits the closet while a scan thread
# may be appending to it.
LOCK = threading.RLock()


def _atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def available(items: list[dict]) -> list[dict]:
    """Items that can be worn now (not in the wash)."""
    return [it for it in items if not it.get("in_wash")]


class Closet:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.items_dir = self.root / "items"

    @property
    def items_path(self) -> Path:
        return self.root / "items.json"

    @property
    def feedback_path(self) -> Path:
        return self.root / "feedback.json"

    # ---- items -------------------------------------------------------------
    def load_items(self) -> list[dict]:
        if not self.items_path.exists():
            return []
        with open(self.items_path) as f:
            return json.load(f)

    def save_items(self, items: list[dict]) -> None:
        with LOCK:
            _atomic_write_json(self.items_path, items)

    def image_path(self, item: dict, thumb: bool = True) -> Path:
        return self.root / (item.get("thumb") if thumb and item.get("thumb") else item["image"])

    def update_item(self, item_id: str, **fields) -> None:
        with LOCK:
            items = self.load_items()
            for it in items:
                if it["id"] == item_id:
                    it.update(fields)
            self.save_items(items)

    # ---- laundry ------------------------------------------------------------
    def set_in_wash(self, ids: list[str], in_wash: bool = True) -> None:
        """Mark items as in the wash (left out of suggestions) or clean again."""
        ids = set(ids)
        with LOCK:
            items = self.load_items()
            for it in items:
                if it["id"] in ids:
                    it["in_wash"] = bool(in_wash)
            self.save_items(items)

    def all_clean(self) -> int:
        """Mark everything clean; returns how many items came out of the wash."""
        with LOCK:
            items = self.load_items()
            n = sum(bool(it.get("in_wash")) for it in items)
            for it in items:
                it["in_wash"] = False
            self.save_items(items)
        return n

    def delete_items(self, ids: list[str]) -> None:
        ids = set(ids)
        with LOCK:
            items = self.load_items()
            for it in items:
                if it["id"] in ids:
                    for key in ("image", "thumb"):
                        if it.get(key):
                            (self.root / it[key]).unlink(missing_ok=True)
            self.save_items([it for it in items if it["id"] not in ids])
            for name in ("embeddings", "compat_embeddings"):
                ids_e, vecs = self.load_embeddings(name)
                keep = [i for i, x in enumerate(ids_e) if x not in ids]
                if len(keep) < len(ids_e):
                    self.save_embeddings([ids_e[i] for i in keep], vecs[keep] if len(vecs) else vecs, name,
                                         self._encoder_of(name))

    def merge_items(self, keep_id: str, merge_ids: list[str]) -> None:
        """Merge duplicates into keep_id: sum detection counts, average embeddings."""
        merge_ids = [m for m in merge_ids if m != keep_id]
        if not merge_ids:
            return
        with LOCK:
            items = {it["id"]: it for it in self.load_items()}
            keep = items[keep_id]
            keep["n_detections"] = sum(items[i].get("n_detections", 1) for i in [keep_id, *merge_ids])
            keep["merged_from"] = keep.get("merged_from", []) + merge_ids
            self.save_items(list(items.values()))
            ids_e, vecs = self.load_embeddings()
            pos = {x: i for i, x in enumerate(ids_e)}
            group = [pos[i] for i in [keep_id, *merge_ids] if i in pos]
            if group and keep_id in pos:
                v = vecs[group].mean(0)
                vecs[pos[keep_id]] = v / (np.linalg.norm(v) + 1e-9)
                self.save_embeddings(ids_e, vecs)
            self.delete_items(merge_ids)

    # ---- embeddings ---------------------------------------------------------
    # "embeddings": FashionCLIP (dedupe + tagging). "compat_embeddings": the outfit model's encoder,
    # one vector per item from its saved cutout; its .npz records which encoder made it.
    def load_embeddings(self, name: str = "embeddings") -> tuple[list[str], np.ndarray]:
        p = self.root / f"{name}.npz"
        if not p.exists():
            return [], np.zeros((0, 0), np.float32)
        z = np.load(p, allow_pickle=False)
        return [str(x) for x in z["ids"]], z["vectors"]

    def save_embeddings(self, ids: list[str], vectors: np.ndarray, name: str = "embeddings",
                        encoder: str | None = None) -> None:
        with LOCK:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self.root / f"{name}.tmp.npz"
            extra = {"encoder": np.array(encoder)} if encoder else {}
            np.savez(tmp, ids=np.array(ids, dtype=str), vectors=np.asarray(vectors, np.float32), **extra)
            os.replace(tmp, self.root / f"{name}.npz")

    def _encoder_of(self, name: str) -> str | None:
        p = self.root / f"{name}.npz"
        if not p.exists():
            return None
        z = np.load(p, allow_pickle=False)
        return str(z["encoder"]) if "encoder" in z.files else None

    def load_compat_embeddings(self, encoder: str) -> dict[str, np.ndarray]:
        """id -> vector from `encoder`; empty if the stored vectors came from a different encoder."""
        p = self.root / "compat_embeddings.npz"
        if not p.exists():
            return {}
        z = np.load(p, allow_pickle=False)
        if "encoder" not in z.files or str(z["encoder"]) != encoder:
            return {}
        return dict(zip((str(x) for x in z["ids"]), z["vectors"]))

    def add_compat_embeddings(self, encoder: str, vectors: dict[str, np.ndarray]) -> None:
        """Add/replace vectors for these ids (vectors from another encoder are dropped)."""
        if not vectors:
            return
        with LOCK:
            have = self.load_compat_embeddings(encoder)
            have.update(vectors)
            live = {it["id"] for it in self.load_items()}
            ids = [i for i in have if i in live]
            self.save_embeddings(ids, np.stack([have[i] for i in ids]) if ids else np.zeros((0, 0)),
                                 "compat_embeddings", encoder)

    # ---- feedback -----------------------------------------------------------
    def load_feedback(self) -> list[dict]:
        if not self.feedback_path.exists():
            return []
        with open(self.feedback_path) as f:
            return json.load(f)

    def add_feedback(self, item_ids: list[str], vote: int, context: dict | None = None) -> None:
        with LOCK:
            fb = self.load_feedback()
            fb.append({"items": sorted(item_ids), "vote": int(vote), "ts": time.time(), **(context or {})})
            _atomic_write_json(self.feedback_path, fb)

    # ---- wear history and settings -----------------------------------------------
    @property
    def wear_path(self) -> Path:
        return self.root / "wear_log.json"

    def load_wear_log(self) -> list[dict]:
        if not self.wear_path.exists():
            return []
        with open(self.wear_path) as f:
            return json.load(f)

    def log_wear(self, item_ids: list[str], day: str | None = None, context: dict | None = None) -> None:
        """Record that an outfit was worn on `day` (ISO date, default today)."""
        from datetime import date

        with LOCK:
            log = self.load_wear_log()
            log.append({"date": day or date.today().isoformat(), "items": sorted(item_ids), "ts": time.time(),
                        **(context or {})})
            _atomic_write_json(self.wear_path, log)

    @property
    def settings_path(self) -> Path:
        return self.root / "settings.json"

    def load_settings(self) -> dict:
        if not self.settings_path.exists():
            return {}
        with open(self.settings_path) as f:
            return json.load(f)

    def update_settings(self, **fields) -> dict:
        with LOCK:
            s = {**self.load_settings(), **fields}
            _atomic_write_json(self.settings_path, s)
        return s

    def clear(self) -> None:
        with LOCK:
            shutil.rmtree(self.root, ignore_errors=True)
