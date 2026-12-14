"""FashionCLIP image/text embeddings and zero-shot classification."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed_images(self, images: list[np.ndarray]) -> np.ndarray: ...
    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def zero_shot(image_emb: np.ndarray, text_emb: np.ndarray, temperature: float = 100.0) -> np.ndarray:
    """Softmax over labels for one (d,) image embedding vs (m, d) text embeddings."""
    logits = temperature * (l2norm(text_emb) @ l2norm(image_emb))
    e = np.exp(logits - logits.max())
    return e / e.sum()


def _features(out):
    # transformers v5 may return a ModelOutput instead of a bare tensor.
    if hasattr(out, "pooler_output") and not hasattr(out, "shape"):
        return out.pooler_output
    return out


def product_shot(rgba: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """An RGBA cutout as a Polyvore-style product shot: on white, square, the item filling the
    longer side (Polyvore images are 300x300 with the item spanning ~99% of the longer side)."""
    a = rgba[..., 3]
    ys, xs = np.nonzero(a)
    if len(ys):
        rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    al = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = (rgba[..., :3] * al + 255 * (1 - al)).astype(np.uint8)
    h, w = rgb.shape[:2]
    side = int(round(max(h, w) * (1 + 2 * margin)))
    out = np.full((side, side, 3), 255, np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    out[y0:y0 + h, x0:x0 + w] = rgb
    return out


# Image encoders the compatibility model can be trained on, by the name compat/ uses for them.
COMPAT_ENCODERS = {"zooclaw_fashionsiglip2": "srpone/zooclaw-fashionsiglip2"}


class SiglipImageEmbedder:
    """Image tower only of a (Siglip/Siglip2) model, for the compatibility model's inputs.

    Same preprocessing and output as compat.embed_items.HFSiglipImageEmbedder (the vision tower's
    pooled output, L2-normalised), without loading the text tower (~3/4 of the weights)."""

    def __init__(self, model_id: str, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel

        from .device import align_weights, get_device

        self.torch = torch
        self.device = device or get_device()
        from transformers.utils import logging as hf_logging

        self.processor = AutoImageProcessor.from_pretrained(model_id)
        level = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()  # the checkpoint's text-tower weights are skipped on purpose
        try:
            model = SiglipVisionModel.from_pretrained(model_id)
        finally:
            hf_logging.set_verbosity(level)
        self.model = align_weights(model.to(self.device), self.device).eval()

    def embed_images(self, images: list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        from PIL import Image

        out = []
        for i in range(0, len(images), batch_size):
            batch = [Image.fromarray(im) for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                out.append(self.model(**inputs).pooler_output.float().cpu().numpy())
        return l2norm(np.concatenate(out)) if out else np.zeros((0, self.model.config.hidden_size), np.float32)


class FashionClipEmbedder:
    def __init__(self, model_id: str = "patrickjohncyh/fashion-clip", device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        from .device import align_weights, get_device

        self.torch = torch
        self.device = device or get_device()
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = align_weights(CLIPModel.from_pretrained(model_id).to(self.device), self.device).eval()
        self._text_cache: dict[str, np.ndarray] = {}

    def embed_images(self, images: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        from PIL import Image

        out = []
        for i in range(0, len(images), batch_size):
            batch = [Image.fromarray(im) for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                feats = _features(self.model.get_image_features(**inputs))
            out.append(feats.float().cpu().numpy())
        return l2norm(np.concatenate(out)) if out else np.zeros((0, 512), np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if t not in self._text_cache))
        if missing:
            inputs = self.processor(text=missing, return_tensors="pt", padding=True).to(self.device)
            with self.torch.inference_mode():
                feats = l2norm(_features(self.model.get_text_features(**inputs)).float().cpu().numpy())
            if not np.isfinite(feats).all():
                raise RuntimeError("non-finite text embeddings; are the model weights aligned?")
            self._text_cache.update(zip(missing, feats))
        return np.stack([self._text_cache[t] for t in texts])
