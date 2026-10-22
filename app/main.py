"""
Grass Replacement AI Agent — FastAPI backend.

Endpoints
---------
GET  /health   -> service + segmentation-engine status (no model load)
POST /analyze  -> multipart image upload; JSON stats + grass mask (base64 PNG)
POST /repair   -> multipart image upload + form params
                  (mode=recolor|repair|auto, tone=match|#RRGGBB|preset,
                   strength=0..1, use_model=true|false)
                  returns the repaired PNG (stats in X-Grass-* headers)

The frontend (Vercel) calls this service via its public URL
(see README — Vercel itself cannot run these models).
"""
from __future__ import annotations

import base64
import io
import json

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image

from . import pipeline, segmentation

app = FastAPI(title="Grass Replacement AI Agent", version="1.0.0")

# Open CORS: the Vercel frontend (any origin) must be able to call this.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Grass-Stats"],
)


def _load_rgb(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "grass-replacement-ai-agent",
        "version": "1.0.0",
        "segmentation": segmentation.status(),
        "opencv_available": pipeline.HAS_CV2,
    }


def _bool_form(value: str | None, default: bool = True) -> bool:
    """Parse a bool form field. NOTE: FastAPI 0.158 injects False for an
    omitted `bool` Form field, so bools arrive as strings and are parsed
    here — omitted means `default`."""
    if value is None:
        return default
    return value.strip().lower() in ("true", "1", "yes", "on")


@app.post("/analyze")
async def analyze_endpoint(file: UploadFile = File(...), use_model: str | None = Form(None)):
    rgb = _load_rgb(await file.read())
    result = pipeline.analyze(rgb, use_model=_bool_form(use_model, True))
    mask_png = _png_bytes((result["grass_mask"] * 255).astype(np.uint8))
    dead_png = _png_bytes((result["dead"] * 255).astype(np.uint8))
    payload = dict(result["stats"])
    payload["mask_png_base64"] = base64.b64encode(mask_png).decode()
    payload["dead_mask_png_base64"] = base64.b64encode(dead_png).decode()
    return JSONResponse(payload)


@app.post("/repair")
async def repair_endpoint(
    file: UploadFile = File(...),
    mode: str = Form("repair"),
    tone: str = Form("match"),
    strength: float = Form(1.0),
    use_model: str | None = Form(None),
):
    rgb = _load_rgb(await file.read())
    result = pipeline.repair(
        rgb, mode=mode, tone=tone, strength=float(np.clip(strength, 0.0, 1.0)),
        use_model=_bool_form(use_model, True),
    )
    png = _png_bytes(result["image"])
    return Response(
        content=png,
        media_type="image/png",
        headers={"X-Grass-Stats": json.dumps(result["stats"])},
    )
