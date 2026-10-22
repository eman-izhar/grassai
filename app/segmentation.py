"""
Semantic segmentation for grass / ground areas.

Primary engine: SegFormer-B0 fine-tuned on ADE20k
(``nvidia/segformer-b0-finetuned-ade-512-512``) via Hugging Face
``transformers``, running on CPU.

The ADE20k label mapping is read from the model's own ``config.id2label``
at load time (never hard-coded), and labels whose names match grass /
field / earth / ground / land / lawn are treated as "grass area".

Fallback engine: if the model cannot be downloaded or loaded (offline
host, not enough RAM, SEG_ENGINE=colour, ...), ``segment()`` raises
``SegmentationUnavailable`` and the caller falls back to the verified
colour/texture pipeline in :mod:`app.pipeline`. The API reports
honestly which engine actually produced each mask (``engine_used``).
"""
from __future__ import annotations

import os
import threading

import numpy as np

MODEL_ID = os.environ.get("SEG_MODEL_ID", "nvidia/segformer-b0-finetuned-ade-512-512")
# substring matches against lower-cased ADE20k label names
GRASS_LABEL_TOKENS = ("grass", "field", "earth", "ground", "lawn", "land")

_lock = threading.Lock()
_model = None
_processor = None
_grass_label_ids: list[int] = []
_load_error: str | None = None
_load_attempted = False


def _try_load():
    """Load the SegFormer model once (lazy, thread-safe)."""
    global _model, _processor, _grass_label_ids, _load_error, _load_attempted
    if _load_attempted:
        return _model is not None
    with _lock:
        if _load_attempted:
            return _model is not None
        _load_attempted = True
        if os.environ.get("SEG_ENGINE", "auto").lower() == "colour":
            _load_error = "SEG_ENGINE=colour (SegFormer disabled by configuration)"
            return False
        try:
            import torch  # noqa: F401  (presence check, clearer error)
            from transformers import (
                SegformerForSemanticSegmentation,
                SegformerImageProcessor,
            )

            _processor = SegformerImageProcessor.from_pretrained(MODEL_ID)
            _model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
            _model.eval()
            id2label = _model.config.id2label or {}
            _grass_label_ids = [
                int(idx)
                for idx, name in id2label.items()
                if any(tok in str(name).lower() for tok in GRASS_LABEL_TOKENS)
            ]
            if not _grass_label_ids:
                _load_error = f"no grass-like ADE20k labels found in {id2label}"
                _model, _processor = None, None
                return False
            return True
        except Exception as exc:  # download failure, OOM, missing deps, ...
            _load_error = f"{type(exc).__name__}: {exc}"
            _model, _processor = None, None
            return False


class SegmentationUnavailable(RuntimeError):
    pass


def status() -> dict:
    """Report engine configuration without forcing a model load."""
    return {
        "configured_engine": os.environ.get("SEG_ENGINE", "auto"),
        "model_id": MODEL_ID,
        "model_loaded": _model is not None,
        "grass_label_ids": _grass_label_ids,
        "load_error": _load_error,
    }


def segment(rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Return (grass_mask_bool, info) for an HxWx3 uint8/float RGB array.

    Raises SegmentationUnavailable if SegFormer cannot run, so the
    caller can fall back and label the result honestly.
    """
    if not _try_load():
        raise SegmentationUnavailable(_load_error or "SegFormer unavailable")
    import torch
    from PIL import Image

    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    inputs = _processor(images=img, return_tensors="pt")
    with torch.no_grad():
        logits = _model(**inputs).logits  # 1 x C x h x w (low res)
    # upsample logits to the original image size, then argmax
    upsampled = torch.nn.functional.interpolate(
        logits, size=(img.height, img.width), mode="bilinear", align_corners=False
    )
    pred = upsampled.argmax(dim=1)[0].cpu().numpy()
    mask = np.isin(pred, np.array(_grass_label_ids))
    info = {
        "engine_used": "segformer",
        "model_id": MODEL_ID,
        "grass_label_ids": _grass_label_ids,
        "labels_present": sorted(int(x) for x in np.unique(pred)),
    }
    return mask, info
