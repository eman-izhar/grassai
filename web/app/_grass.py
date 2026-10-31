"""
Grass Replacement engine for the Vercel-only (free) deployment.

Shared by the Vercel Python serverless functions in this folder
(health.py / analyze.py / repair.py). Stdlib + numpy + Pillow ONLY -
no torch, no OpenCV - so the functions stay well inside Vercel's
size / cold-start limits.

Pipeline (verified October 2026 on Eman's test photo,
612x408: healthy grass 76.2%, dead straw 22.9%, matched tone #5A7C38):

* Healthy vs dead-straw separation in HSV space.
* The matched green is *sampled from the photo itself*
  (median of the healthy pixels), never a fixed green.
* Plain recolour of straw patches looks neon/flat (verified), so
  'repair' fills dead patches with **real grass texture mirrored
  from the same row** of the same photo (same perspective scale and
  light), adapted to the local brightness, with feathered edges and
  green islands preserved. Leftover pixels (no healthy donor in any
  flip) get a textured-recolour fill that keeps their own detail.

Segmentation:
* If env ``HF_TOKEN`` is set, the Hugging Face Inference API is
  called for ``nvidia/segformer-b0-finetuned-ade-512-512``
  (image-segmentation). Labels matching grass / field / land /
  earth / ground / lawn are combined into a lawn mask and unioned
  with the colour grass mask (model = where ground/grass is,
  colour = which of it is dead).
* On ANY failure - no token, timeout, non-200, unexpected payload -
  the colour engine runs and the result is labelled honestly
  ``engine_used == "colour-fallback"``. A successful model call
  reports ``engine_used == "segformer-api"``.
* The token is never printed or logged.
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageFilter

MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
HF_API_URL = (
    "https://router.huggingface.co/hf-inference/models/" + MODEL_ID
)

# Nano Banana Pro (Gemini 3 Pro Image) - generative, photorealistic edits.
# Needs env GEMINI_API_KEY (her own key, set in Vercel, never via chat).
GEMINI_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-3-pro-image-preview")
GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    + GEMINI_MODEL
    + ":generateContent"
)
GEMINI_TIMEOUT_S = 55  # stay inside Vercel's 60s function limit
# If the Pro model reports quota/billing limits (HTTP 429/403), the free
# tier of the Flash image model (the original "Nano Banana") is tried next.
GEMINI_FALLBACK_MODEL = "gemini-2.5-flash-image"
GEMINI_TONE_PHRASES = {
    "match": "matching the colour, density, texture, lighting and "
             "perspective of the healthy grass already in this photo",
    "emerald": "in a rich emerald green, consistent with the photo's light",
    "deep-forest": "in a deep forest green, consistent with the photo's light",
    "kentucky-blue": "in a blue-green Kentucky bluegrass tone, consistent "
                     "with the photo's light",
    "golden-dry": "in a warm golden-green tone, consistent with the photo's light",
    "lush": "in a lush, vivid green, consistent with the photo's light",
}
GRASS_LABEL_TOKENS = ("grass", "field", "land", "earth", "ground", "lawn")
HF_TIMEOUT_S = 20
MAX_DIM = 1600  # downscale very large uploads: serverless time/memory

TONES = {
    "emerald": (30, 140, 60),
    "deep-forest": (30, 107, 46),
    "kentucky-blue": (62, 122, 52),
    "golden-dry": (120, 138, 62),
    "lush": (46, 139, 46),
}


# ------------------------------------------------------------------ helpers
def _hsv(rgb: np.ndarray):
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("HSV")
    hsv = np.asarray(im).astype(np.float32)
    return hsv[..., 0] * 360.0 / 255.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0


def _hex(rgb) -> str:
    return "#%02X%02X%02X" % tuple(int(round(float(c))) for c in rgb)


def parse_tone(tone, matched: np.ndarray) -> np.ndarray:
    if not tone or str(tone).lower() in ("match", "auto", "match-photo"):
        return matched.copy()
    t = str(tone).strip()
    if t.startswith("#") and len(t) == 7:
        try:
            return np.array([int(t[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
        except ValueError:
            return matched.copy()
    if t.lower() in TONES:
        return np.array(TONES[t.lower()], dtype=np.float32)
    return matched.copy()


def _clean_mask(mask_bool: np.ndarray, feather: float = 2.5):
    """(hard_bool, soft_alpha 0..1): specks removed, edges feathered (PIL)."""
    m = Image.fromarray((mask_bool * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MedianFilter(5))
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(3))
    hard = np.asarray(m) > 127
    soft = np.asarray(m.filter(ImageFilter.GaussianBlur(feather))).astype(np.float32) / 255.0
    soft = np.clip((soft - 0.2) / 0.6, 0, 1)
    return hard, soft


def load_rgb(data: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if max(im.size) > MAX_DIM:
        im.thumbnail((MAX_DIM, MAX_DIM), Image.LANCZOS)
    return np.asarray(im)


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def decode_image_field(value: str) -> bytes:
    """Accept a data URL or bare base64; return raw image bytes."""
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    return base64.b64decode(value)


# ------------------------------------------------------------------ colour masks
def colour_masks(rgb: np.ndarray) -> dict:
    """Healthy / dead / any-grass masks from colour alone (verified thresholds)."""
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h, s, v = _hsv(rgb)
    healthy = (G > R + 5) & (G >= B + 8) & (h > 65) & (h < 175) & (s > 0.18)
    dead = (R >= G - 5) & (G > B + 10) & (h > 22) & (h < 68) & (s > 0.12) & (s < 0.75) & (v > 0.25) & (~healthy)
    dead2 = (R > B + 25) & (G > B + 15) & (h >= 20) & (h < 70) & (v > 0.45) & (v < 0.92) & (s > 0.10) & (~healthy) & (R >= G - 12)
    pale = (R > B + 18) & (G > B + 8) & (h >= 15) & (h < 78) & (v > 0.5) & (v < 0.92) & (~healthy) & (s < 0.35) & (R > G - 18)
    dead_all = dead | dead2 | pale
    return {"healthy": healthy, "dead": dead_all, "grass_colour": healthy | dead_all}


# ------------------------------------------------------------------ HF Inference API
def parse_hf_segments(payload, shape) -> np.ndarray | None:
    """
    Parse an HF image-segmentation payload into a boolean lawn mask.

    ``payload`` is the decoded JSON: a list of
    {"label": str, "score": float, "mask": "<base64 PNG>"}.
    ``shape`` is (H, W) of the source image; masks are resized to it.
    Returns None when the payload holds nothing usable.
    """
    if not isinstance(payload, list) or not payload:
        return None
    H, W = shape
    lawn = np.zeros((H, W), dtype=bool)
    found = False
    for seg in payload:
        if not isinstance(seg, dict):
            continue
        label = str(seg.get("label", "")).lower()
        if not any(tok in label for tok in GRASS_LABEL_TOKENS):
            continue
        mask_b64 = seg.get("mask")
        if not mask_b64:
            continue
        try:
            mim = Image.open(io.BytesIO(base64.b64decode(mask_b64))).convert("L")
        except Exception:
            continue
        if mim.size != (W, H):
            mim = mim.resize((W, H), Image.NEAREST)
        lawn |= np.asarray(mim) > 127
        found = True
    return lawn if found else None


SEG_MODELS = [
    MODEL_ID,  # nvidia/segformer-b0-finetuned-ade-512-512
    "facebook/mask2former-swin-base-ade-semantic",
    "openmmlab/upernet-convnext-small",
    "nvidia/segformer-b5-finetuned-ade-640-640",
]


def segformer_api_mask(rgb: np.ndarray, token: str | None = None, opener=None):
    """
    Semantic segmentation via the HF Inference router.

    Tries several ADE20k models (all share the grass/field labels) and
    returns (lawn_mask_bool, info) from the first that answers. Raises
    RuntimeError listing every model's error so failures are diagnosable.
    The token is only used in the Authorization header - never logged.
    """
    token = token if token is not None else os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set")
    body = png_bytes(rgb)
    open_fn = opener or urllib.request.urlopen
    errors = []
    for model in SEG_MODELS:
        url = "https://router.huggingface.co/hf-inference/models/" + model
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "image/png",
            },
        )
        try:
            with open_fn(req, timeout=HF_TIMEOUT_S) as resp:
                status = getattr(resp, "status", 200)
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:160]
            except Exception:
                pass
            errors.append("%s -> HTTP %s: %s" % (model.split("/")[-1], exc.code, detail))
            continue
        except Exception as exc:
            errors.append("%s -> %s" % (model.split("/")[-1], type(exc).__name__))
            continue
        if status != 200:
            errors.append("%s -> HTTP %s" % (model.split("/")[-1], status))
            continue
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            errors.append("%s -> bad JSON" % model.split("/")[-1])
            continue
        mask = parse_hf_segments(payload, rgb.shape[:2])
        if mask is None:
            errors.append("%s -> no grass segments" % model.split("/")[-1])
            continue
        labels = [str(x.get("label")) for x in payload if isinstance(x, dict)]
        return mask, {"engine_used": "segformer-api", "model_id": model, "labels": labels}
    raise RuntimeError("HF segmentation failed - " + " | ".join(errors))


# ------------------------------------------------------------------ analyze
def analyze(rgb: np.ndarray, use_api: bool = True) -> dict:
    rgb = rgb.astype(np.float32)
    masks = colour_masks(rgb)
    healthy, dead = masks["healthy"], masks["dead"]
    grass_mask = masks["grass_colour"]
    engine_info = {"engine_used": "colour-fallback", "model_id": None}

    if use_api:
        try:
            model_mask, info = segformer_api_mask(rgb)
            engine_info = info
            grass_mask = model_mask | masks["grass_colour"]
            dead = dead & grass_mask
            healthy = healthy & grass_mask
        except Exception as exc:  # no token / timeout / API error -> colour
            engine_info = {"engine_used": "colour-fallback", "model_error": str(exc)}

    med_healthy = (
        np.median(rgb[healthy], axis=0) if healthy.sum() > 50
        else np.array([90.0, 124.0, 56.0])
    )
    med_dead = np.median(rgb[dead], axis=0) if dead.sum() > 50 else np.array([0.0, 0.0, 0.0])
    stats = {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "grass_pct": round(float(grass_mask.mean() * 100), 1),
        "healthy_pct": round(float(healthy.mean() * 100), 1),
        "dead_pct": round(float(dead.mean() * 100), 1),
        "healthy_tone_hex": _hex(med_healthy),
        "healthy_tone_rgb": [int(round(float(c))) for c in med_healthy],
        "dead_tone_hex": _hex(med_dead) if dead.sum() > 50 else None,
        "engine_used": engine_info.get("engine_used"),
        "segmentation": engine_info,
    }
    return {"stats": stats, "grass_mask": grass_mask, "healthy": healthy,
            "dead": dead, "matched_tone": med_healthy}


# ------------------------------------------------------------------ repair
def repair(rgb: np.ndarray, mode: str = "auto", tone="match",
           strength: float = 1.0, use_api: bool = True) -> dict:
    """
    mode: 'recolor' | 'repair' (dead-patch texture fill) | 'auto'
          (auto -> repair when dead patches >= 2% of frame, else recolor)
    tone: 'match' | '#RRGGBB' | preset name (see TONES)
    strength: 0..1 blend of the fix over the original
    """
    rgb = rgb.astype(np.float32)
    a = analyze(rgb, use_api=use_api)
    healthy, dead = a["healthy"], a["dead"]
    target = parse_tone(tone, a["matched_tone"])
    mode = (mode or "auto").lower()
    if mode == "auto":
        mode = "repair" if a["stats"]["dead_pct"] >= 2.0 else "recolor"
    if mode not in ("repair", "recolor"):
        mode = "repair"

    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Yblur = np.asarray(
        Image.fromarray(Y.astype(np.uint8)).filter(ImageFilter.GaussianBlur(18))
    ).astype(np.float32)

    if mode == "recolor":
        hard, alpha = _clean_mask(a["grass_mask"])
        med_y = float(np.median(Yblur[a["grass_mask"]])) if a["grass_mask"].any() else 120.0
        ratio = np.clip(Yblur / max(med_y, 1.0), 0.55, 1.45)
        base = target[None, None, :] * ratio[..., None]
        out = rgb * (1 - alpha[..., None]) + base * alpha[..., None]
        method = "recolor"
    else:
        hard, alpha = _clean_mask(dead)
        core_im = Image.fromarray((dead * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
        core = np.asarray(core_im.filter(ImageFilter.MaxFilter(9))) > 127
        interior = core & hard & (~healthy)
        alpha[interior] = np.maximum(alpha[interior], 0.95)

        d1 = np.fliplr(rgb); b1 = np.fliplr(dead)
        d2 = np.flipud(rgb); b2 = np.flipud(dead)
        d3 = np.flipud(np.fliplr(rgb)); b3 = np.flipud(np.fliplr(dead))
        fill = np.zeros_like(rgb)
        use1 = ~b1
        use2 = (~use1) & (~b2)
        use3 = (~use1) & (~use2) & (~b3)
        fill[use1] = d1[use1]; fill[use2] = d2[use2]; fill[use3] = d3[use3]
        rest = ~(use1 | use2 | use3) & (alpha > 0.3)

        # Leftover pixels (no healthy donor in any flip): textured fill
        # BEFORE compositing - target tone scaled by the mirrored donor's
        # own luminance detail (the grass_fix4 method; using the dead
        # pixel's own dark luminance here leaves dark clumps, verified).
        if rest.any():
            Yd1 = 0.299 * d1[..., 0] + 0.587 * d1[..., 1] + 0.114 * d1[..., 2]
            med_dead_y = float(np.median(Y[dead])) if dead.any() else 150.0
            scale = np.clip(Yd1 / max(med_dead_y, 1.0), 0.6, 1.25)
            fill[rest] = np.clip(
                target[None, None, :] * 0.95 * scale[..., None], 0, 255
            )[rest]
            a["stats"]["leftover_px"] = int(rest.sum())
            a["stats"]["leftover_method"] = "textured-recolor"

        fill_area = (alpha > 0.5) & (use1 | use2 | use3)
        if fill_area.sum() > 50 and tone and str(tone).lower() not in ("match", "auto", "match-photo"):
            donor_med = np.median(fill[fill_area], axis=0)
            tint = np.clip(target / np.maximum(donor_med, 1.0), 0.75, 1.35)
            fill = np.clip(fill * tint[None, None, :], 0, 255)

        F_L = 0.299 * fill[..., 0] + 0.587 * fill[..., 1] + 0.114 * fill[..., 2]
        Fblur = np.asarray(
            Image.fromarray(np.clip(F_L, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(18))
        ).astype(np.float32)
        adj = np.clip((Yblur + 30) / (Fblur + 30), 0.86, 1.14)
        fill = np.clip(fill * adj[..., None], 0, 255)

        out = rgb * (1 - alpha[..., None]) + fill * alpha[..., None]
        method = "dead-patch-repair"

    if strength < 1.0:
        out = rgb * (1 - strength) + out * strength
    a["stats"]["method_applied"] = method
    a["stats"]["tone_applied_hex"] = _hex(target)
    a["stats"]["strength"] = strength
    return {"image": np.clip(out, 0, 255).astype(np.uint8), "stats": a["stats"],
            "grass_mask": a["grass_mask"], "dead": dead}


# ------------------------------------------------------------- repair v2
def _mirror_fill(rgb, donor, target_area, alpha, target_tone):
    """Flip-donor fill (v2.1 method): crisp for scattered dead patches
    surrounded by donor grass. Returns (fill, covered_fraction, leftover)."""
    d1 = np.fliplr(rgb); b1 = np.fliplr(donor)
    d2 = np.flipud(rgb); b2 = np.flipud(donor)
    d3 = np.flipud(np.fliplr(rgb)); b3 = np.flipud(np.fliplr(donor))
    fill = np.zeros_like(rgb)
    use1 = b1
    use2 = (~use1) & b2
    use3 = (~use1) & (~use2) & b3
    fill[use1] = d1[use1]; fill[use2] = d2[use2]; fill[use3] = d3[use3]
    filled = use1 | use2 | use3
    zone = alpha > 0.3
    covered = float((filled & zone).sum()) / max(float(zone.sum()), 1.0)
    grade_area = filled & zone
    if int(grade_area.sum()) > 50:
        donor_med = np.median(fill[grade_area], axis=0)
        shift = target_tone - donor_med
        fill = np.clip(fill + shift[None, None, :] * 0.85, 0, 255)
    rest = ~filled & zone
    leftover = int(rest.sum())
    if rest.any():
        Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        med_dead_y = float(np.median(Y[target_area])) if target_area.any() else 150.0
        Yd1 = 0.299 * d1[..., 0] + 0.587 * d1[..., 1] + 0.114 * d1[..., 2]
        scale = np.clip(Yd1 / max(med_dead_y, 1.0), 0.6, 1.25)
        base = np.clip(target_tone[None, None, :] * 0.95 * scale[..., None], 0, 255)
        blur_all = np.asarray(
            Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(3))
        ).astype(np.float32)
        resid = np.where(donor[..., None], rgb - blur_all, 0.0)
        Hh, Ww = rgb.shape[:2]
        grain = np.zeros_like(rgb)
        rng = np.random.default_rng(7)
        donor_pts = np.argwhere(donor)
        if len(donor_pts) > 500:
            tile = 56
            for ty in range(0, Hh, tile):
                for tx in range(0, Ww, tile):
                    hh2 = min(tile, Hh - ty); ww2 = min(tile, Ww - tx)
                    cy, cx = donor_pts[rng.integers(0, len(donor_pts))]
                    sy = min(max(cy - tile // 2, 0), max(Hh - tile, 0))
                    sx = min(max(cx - tile // 2, 0), max(Ww - tile, 0))
                    grain[ty:ty + hh2, tx:tx + ww2] = resid[sy:sy + hh2, sx:sx + ww2]
        fill[rest] = np.clip(base + grain * 0.9, 0, 255)[rest]
    return fill, covered, leftover


def _block_fill(rgb, donor, target_area, target_tone, big_blur=False):
    """
    Block texture synthesis with per-block colour transfer: for big
    bare areas (where flip-donors run out), copy real grass blocks from
    the photo's own donor areas and re-grade each block's colour
    statistics onto the desired green (Reinhard-style mean/std transfer).
    Returns (fill, leftover_px).
    """
    Ymap = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    _br = max(24, rgb.shape[1] // 12) if big_blur else 24
    YblurD = np.asarray(
        Image.fromarray(Ymap.astype(np.uint8)).filter(ImageFilter.GaussianBlur(_br))
    ).astype(np.float32)
    medY_donor = float(np.median(Ymap[donor])) if int(donor.sum()) > 50 else 120.0
    ratioD = np.clip(YblurD / max(medY_donor, 1.0), 0.72, 1.28)
    desired = np.clip(target_tone[None, None, :] * ratioD[..., None], 0, 255)

    Hh, Ww = rgb.shape[:2]
    BS = 44 if min(Hh, Ww) >= 200 else 24
    ST = max(BS - 16, 8)
    donor_blocks = []
    for by in range(0, Hh - BS + 1, 16):
        for bx in range(0, Ww - BS + 1, 16):
            if float(donor[by:by + BS, bx:bx + BS].mean()) >= 0.85:
                blk = rgb[by:by + BS, bx:bx + BS]
                donor_blocks.append((
                    float(blk.reshape(-1, 3).mean(axis=0).mean()),
                    by, bx,
                    blk.reshape(-1, 3).mean(axis=0),
                    np.maximum(blk.reshape(-1, 3).std(axis=0), 6.0),
                ))
    fill = desired.copy()
    leftover = int(target_area.sum())
    if donor_blocks:
        acc = np.zeros_like(rgb)
        wsum = np.zeros((Hh, Ww), dtype=np.float32)
        wy = np.clip(np.minimum(np.arange(BS), BS - 1 - np.arange(BS)) / 8.0, 0, 1) ** 0.5
        win = (wy[:, None] * wy[None, :]).astype(np.float32)
        don_std_global = np.median(
            np.stack([db[4] for db in donor_blocks]), axis=0) * 0.9
        n = 0
        for by in range(0, Hh, ST):
            for bx in range(0, Ww, ST):
                hh = min(BS, Hh - by); ww = min(BS, Ww - bx)
                if hh <= 4 or ww <= 4:
                    continue
                region = target_area[by:by + hh, bx:bx + ww]
                if float(region.mean()) < 0.25:
                    continue
                want_y = float(desired[by:by + hh, bx:bx + ww].reshape(-1, 3).mean())
                cand = sorted(donor_blocks, key=lambda db: abs(db[0] - want_y))[:5]
                _, sy, sx, dmean, _ = cand[n % len(cand)]
                n += 1
                src = rgb[sy:sy + hh, sx:sx + ww]
                smean = src.reshape(-1, 3).mean(axis=0)
                sstd = np.maximum(src.reshape(-1, 3).std(axis=0), 6.0)
                tmean = desired[by:by + hh, bx:bx + ww].reshape(-1, 3).mean(axis=0)
                moved = (src - smean) / sstd * don_std_global + tmean
                w = win[:hh, :ww]
                acc[by:by + hh, bx:bx + ww] += moved * w[..., None]
                wsum[by:by + hh, bx:bx + ww] += w
        covered = wsum > 0.01
        fill = np.where(covered[..., None],
                        acc / np.maximum(wsum, 1e-6)[..., None], fill)
        leftover = int((target_area & (~covered)).sum())
        rest = target_area & (~covered)
        if rest.any():
            blur_all = np.asarray(
                Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).filter(
                    ImageFilter.GaussianBlur(3))
            ).astype(np.float32)
            resid = np.where(donor[..., None], rgb - blur_all, 0.0)
            grain = np.zeros_like(rgb)
            rng = np.random.default_rng(7)
            donor_pts = np.argwhere(donor)
            if len(donor_pts) > 500:
                tile = 56
                for ty in range(0, Hh, tile):
                    for tx in range(0, Ww, tile):
                        hh2 = min(tile, Hh - ty); ww2 = min(tile, Ww - tx)
                        cy, cx = donor_pts[rng.integers(0, len(donor_pts))]
                        sy2 = min(max(cy - tile // 2, 0), max(Hh - tile, 0))
                        sx2 = min(max(cx - tile // 2, 0), max(Ww - tile, 0))
                        grain[ty:ty + hh2, tx:tx + ww2] = resid[sy2:sy2 + hh2, sx2:sx2 + ww2]
            fill[rest] = np.clip(desired + grain * 0.9, 0, 255)[rest]
    return fill, leftover


def _grain_field(rgb: np.ndarray, donor: np.ndarray) -> np.ndarray:
    """High-frequency grass-blade residual tiled from real donor grass -
    restores micro-texture on fills that came out too smooth."""
    blur_all = np.asarray(
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(3))
    ).astype(np.float32)
    resid = np.where(donor[..., None], rgb - blur_all, 0.0)
    Hh, Ww = rgb.shape[:2]
    grain = np.zeros_like(rgb)
    rng = np.random.default_rng(11)
    donor_pts = np.argwhere(donor)
    if len(donor_pts) > 500:
        tile = 30
        for ty in range(0, Hh, tile):
            for tx in range(0, Ww, tile):
                hh = min(tile, Hh - ty); ww = min(tile, Ww - tx)
                cy, cx = donor_pts[rng.integers(0, len(donor_pts))]
                sy = min(max(cy - tile // 2, 0), max(Hh - tile, 0))
                sx = min(max(cx - tile // 2, 0), max(Ww - tile, 0))
                grain[ty:ty + hh, tx:tx + ww] = resid[sy:sy + hh, sx:sx + ww]
    return grain


def repair_v2(rgb: np.ndarray, lawn_mask: np.ndarray, tone="match",
              strength: float = 1.0) -> dict:
    """
    Mask-aware repair ("our own AI" pipeline): an external AI lawn mask
    (SegFormer labels grass/earth/field/land) decides WHERE the lawn is,
    so the house, sky, trees and driveway are never touched. Inside the
    lawn, dead/dirt areas are filled with the photo's own real grass
    texture - crisp flip-donor fill for scattered patches, block texture
    synthesis with colour transfer for big bare areas - then the fill's
    brightness is re-matched to the original light and shade, and the
    surviving tufts are graded toward the same green.
    """
    rgb = rgb.astype(np.float32)
    masks = colour_masks(rgb)
    lawn = lawn_mask.astype(bool)
    h, sat, v = _hsv(rgb)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    strict_healthy = masks["healthy"] & lawn
    donor = lawn & (h > 32) & (h < 175) & (sat > 0.07) & (G >= R - 10) \
        & (G >= B - 4) & (v > 0.15) & (v < 0.97)
    if int(donor.sum()) < 200:
        donor = strict_healthy
    target_area = lawn & (~donor) & (v < 0.96)

    if int(strict_healthy.sum()) >= 200:
        med = np.median(rgb[strict_healthy], axis=0)
    elif int(donor.sum()) >= 50:
        med = np.median(rgb[donor], axis=0)
    else:
        med = np.array([90.0, 124.0, 56.0])
    target_tone = parse_tone(tone, med)
    # keep the target a believable lawn green, never neon: moderate the
    # vivid "best tuft" colour toward the lawn's overall grass colour
    if str(tone).lower() in ("match", "auto", "match-photo") and int(donor.sum()) >= 50:
        don_med_all = np.median(rgb[donor], axis=0)
        target_tone = target_tone * 0.62 + don_med_all * 0.38
        don_lum = float(0.299 * don_med_all[0] + 0.587 * don_med_all[1] + 0.114 * don_med_all[2])
        t_lum = float(0.299 * target_tone[0] + 0.587 * target_tone[1] + 0.114 * target_tone[2])
        if don_lum > 1.0 and t_lum > don_lum * 1.05:
            target_tone = target_tone * (don_lum * 1.05 / t_lum)
    lum = float(0.299 * target_tone[0] + 0.587 * target_tone[1] + 0.114 * target_tone[2])
    mx, mn = float(target_tone.max()), float(target_tone.min())
    if lum > 1.0 and (mx - mn) / lum > 0.85:
        target_tone = target_tone * 0.82 + lum * 0.18

    hard, alpha = _clean_mask(target_area)
    core_im = Image.fromarray((target_area * 255).astype(np.uint8)).filter(
        ImageFilter.MedianFilter(5))
    core = np.asarray(core_im.filter(ImageFilter.MaxFilter(9))) > 127
    interior = core & hard & (~donor)
    alpha[interior] = np.maximum(alpha[interior], 0.95)

    fill, covered_frac, leftover = _mirror_fill(
        rgb, donor, target_area, alpha, target_tone)
    fill_method = "mirror"
    target_frac = float(target_area.mean())
    if covered_frac < 0.85 or target_frac > 0.20:
        fill, leftover = _block_fill(rgb, donor, target_area, target_tone)
        fill_method = "block-synthesis"

    # luminance transfer: keep the area's own light/shade pattern
    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Yblur = np.asarray(
        Image.fromarray(Y.astype(np.uint8)).filter(ImageFilter.GaussianBlur(24))
    ).astype(np.float32)
    F_L = 0.299 * fill[..., 0] + 0.587 * fill[..., 1] + 0.114 * fill[..., 2]
    Fblur = np.asarray(
        Image.fromarray(np.clip(F_L, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(24))
    ).astype(np.float32)
    adj = np.clip((Yblur + 30) / (Fblur + 30), 0.80, 1.25)
    # living grass reads slightly darker than the dry dirt it replaces
    adj = np.clip(adj * 0.92, 0.72, 1.20)
    fill = np.clip(fill * adj[..., None], 0, 255)

    out = rgb * (1 - alpha[..., None]) + fill * alpha[..., None]
    # restore micro-texture where the fill came out smooth (felt look)
    grain_amp = 0.95 if fill_method == "block-synthesis" else 0.45
    grain = _grain_field(rgb, donor)
    out = np.clip(out + grain * (alpha * grain_amp)[..., None], 0, 255)
    # unify surviving tufts toward the same green
    unify = lawn & donor & (alpha < 0.3)
    if int(unify.sum()) > 50:
        don_med = np.median(rgb[donor], axis=0)
        shift = (target_tone - don_med) * 0.35
        graded = np.clip(out + shift[None, None, :], 0, 255)
        out = np.where(unify[..., None], graded, out)
    if strength < 1.0:
        out = rgb * (1 - strength) + out * strength
    stats = {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "grass_pct": round(float(lawn.mean() * 100), 1),
        "healthy_pct": round(float(strict_healthy.mean() * 100), 1),
        "dead_pct": round(float(target_area.mean() * 100), 1),
        "healthy_tone_hex": _hex(med),
        "healthy_tone_rgb": [int(round(float(c))) for c in med],
        "dead_tone_hex": None,
        "engine_used": "ai-mask-synthesis-v2",
        "segmentation": {"source": "browser-segformer", "model_id": MODEL_ID},
        "method_applied": "ai-mask-repair:" + fill_method,
        "tone_applied_hex": _hex(target_tone),
        "strength": strength,
        "leftover_px": leftover,
    }
    return {"image": np.clip(out, 0, 255).astype(np.uint8), "stats": stats,
            "grass_mask": lawn, "dead": target_area}


def _repair_full_v1(rgb: np.ndarray, lawn_mask: np.ndarray | None = None,
                tone="match", strength: float = 1.0) -> dict:
    """
    FULL LAWN replacement: detect the whole lawn (AI mask when given,
    else the colour engine's grass mask) and re-lay ALL of it with
    fresh grass texture synthesised from the photo's own healthiest
    grass - not just the dead patches. The scene's light and shade are
    transferred onto the new lawn so it still sits in the photo.
    """
    rgb = rgb.astype(np.float32)
    masks = colour_masks(rgb)
    engine = "full-lawn-ai"
    if lawn_mask is None:
        lawn = masks["grass_colour"]
        engine = "full-lawn-colourmask"
    else:
        lawn = lawn_mask.astype(bool)
    h, sat, v = _hsv(rgb)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    strict_healthy = masks["healthy"] & lawn
    donor = lawn & (h > 32) & (h < 175) & (sat > 0.07) & (G >= R - 10) \
        & (G >= B - 4) & (v > 0.15) & (v < 0.97)
    if int(donor.sum()) < 200:
        donor = masks["healthy"]
    if int(strict_healthy.sum()) >= 200:
        med = np.median(rgb[strict_healthy], axis=0)
    elif int(donor.sum()) >= 50:
        med = np.median(rgb[donor], axis=0)
    else:
        med = np.array([90.0, 124.0, 56.0])
    target_tone = parse_tone(tone, med)
    if str(tone).lower() in ("match", "auto", "match-photo") and int(donor.sum()) >= 50:
        don_med_all = np.median(rgb[donor], axis=0)
        target_tone = target_tone * 0.62 + don_med_all * 0.38
        don_lum = float(0.299 * don_med_all[0] + 0.587 * don_med_all[1] + 0.114 * don_med_all[2])
        t_lum = float(0.299 * target_tone[0] + 0.587 * target_tone[1] + 0.114 * target_tone[2])
        if don_lum > 1.0 and t_lum > don_lum * 1.05:
            target_tone = target_tone * (don_lum * 1.05 / t_lum)
    lum = float(0.299 * target_tone[0] + 0.587 * target_tone[1] + 0.114 * target_tone[2])
    mx, mn = float(target_tone.max()), float(target_tone.min())
    if lum > 1.0 and (mx - mn) / lum > 0.85:
        target_tone = target_tone * 0.82 + lum * 0.18

    fill, leftover = _block_fill(rgb, donor, lawn, target_tone)

    # luminance transfer: keep the scene's light/shade on the new lawn
    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Yblur = np.asarray(
        Image.fromarray(Y.astype(np.uint8)).filter(ImageFilter.GaussianBlur(24))
    ).astype(np.float32)
    F_L = 0.299 * fill[..., 0] + 0.587 * fill[..., 1] + 0.114 * fill[..., 2]
    Fblur = np.asarray(
        Image.fromarray(np.clip(F_L, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(24))
    ).astype(np.float32)
    adj = np.clip((Yblur + 30) / (Fblur + 30), 0.80, 1.25)
    adj = np.clip(adj * 0.92, 0.72, 1.20)
    fill = np.clip(fill * adj[..., None], 0, 255)

    hard, alpha = _clean_mask(lawn)
    out = rgb * (1 - alpha[..., None]) + fill * alpha[..., None]
    grain = _grain_field(rgb, donor)
    out = np.clip(out + grain * (alpha * 0.95)[..., None], 0, 255)
    if strength < 1.0:
        out = rgb * (1 - strength) + out * strength
    dead_in = lawn & masks["dead"]
    stats = {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "grass_pct": round(float(lawn.mean() * 100), 1),
        "healthy_pct": round(float(strict_healthy.mean() * 100), 1),
        "dead_pct": round(float(dead_in.mean() * 100), 1),
        "healthy_tone_hex": _hex(med),
        "healthy_tone_rgb": [int(round(float(c))) for c in med],
        "dead_tone_hex": None,
        "engine_used": engine,
        "segmentation": {"source": "browser-segformer" if lawn_mask is not None else "colour",
                         "model_id": MODEL_ID},
        "method_applied": "full-lawn-replacement",
        "tone_applied_hex": _hex(target_tone),
        "strength": strength,
        "leftover_px": leftover,
    }
    return {"image": np.clip(out, 0, 255).astype(np.uint8), "stats": stats,
            "grass_mask": lawn, "dead": dead_in}


def _repair_full_v2(rgb: np.ndarray, lawn_mask: np.ndarray | None = None,
                tone="match", strength: float = 1.0) -> dict:
    """
    FULL LAWN replacement v2 - built for a SMOOTH, EVEN result:
    the whole lawn is re-laid from the photo's own healthiest grass,
    the colour is unified across the lawn (patch-scale mottling from
    the old lawn is blurred away; only broad sun/shade survives), and
    the blade texture is applied as luminance-only grain tiled with
    feathered overlaps, so there are no colour speckles or seams.
    """
    rgb = rgb.astype(np.float32)
    masks = colour_masks(rgb)
    engine = "full-lawn-ai"
    if lawn_mask is None:
        lawn = masks["grass_colour"]
        engine = "full-lawn-colourmask"
    else:
        lawn = lawn_mask.astype(bool)
    h, sat, v = _hsv(rgb)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    strict_healthy = masks["healthy"] & lawn
    donor = lawn & (h > 32) & (h < 175) & (sat > 0.07) & (G >= R - 10) \
        & (G >= B - 4) & (v > 0.15) & (v < 0.97)
    if int(donor.sum()) < 200:
        donor = masks["healthy"]
    if int(strict_healthy.sum()) >= 200:
        med = np.median(rgb[strict_healthy], axis=0)
    elif int(donor.sum()) >= 50:
        med = np.median(rgb[donor], axis=0)
    else:
        med = np.array([90.0, 124.0, 56.0])
    target_tone = parse_tone(tone, med)
    if str(tone).lower() in ("match", "auto", "match-photo") and int(donor.sum()) >= 50:
        # lean mostly on the HEALTHY grass colour (fresh green), only a
        # touch of the lawn's average so it still belongs to the photo
        don_med_all = np.median(rgb[donor], axis=0)
        target_tone = med * 0.8 + don_med_all * 0.2 if np.array_equal(target_tone, parse_tone(tone, med)) else target_tone
        don_lum = float(0.299 * don_med_all[0] + 0.587 * don_med_all[1] + 0.114 * don_med_all[2])
        t_lum = float(0.299 * target_tone[0] + 0.587 * target_tone[1] + 0.114 * target_tone[2])
        if don_lum > 1.0 and t_lum > don_lum * 1.12:
            target_tone = target_tone * (don_lum * 1.12 / t_lum)
    lum = float(0.299 * target_tone[0] + 0.587 * target_tone[1] + 0.114 * target_tone[2])
    mx, mn = float(target_tone.max()), float(target_tone.min())
    if lum > 1.0 and (mx - mn) / lum > 0.85:
        target_tone = target_tone * 0.82 + lum * 0.18

    fill, leftover = _block_fill(rgb, donor, lawn, target_tone, big_blur=True)

    # luminance transfer with a WIDE blur: broad sun/shade only, the
    # old lawn's patch-by-patch brightness no longer leaks through
    BR = max(24, rgb.shape[1] // 12)
    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Yblur = np.asarray(
        Image.fromarray(Y.astype(np.uint8)).filter(ImageFilter.GaussianBlur(BR))
    ).astype(np.float32)
    F_L = 0.299 * fill[..., 0] + 0.587 * fill[..., 1] + 0.114 * fill[..., 2]
    Fblur = np.asarray(
        Image.fromarray(np.clip(F_L, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(BR))
    ).astype(np.float32)
    adj = np.clip((Yblur + 30) / (Fblur + 30), 0.82, 1.22)
    adj = np.clip(adj * 0.94, 0.74, 1.18)
    fill = np.clip(fill * adj[..., None], 0, 255)

    hard, alpha = _clean_mask(lawn)
    out = rgb * (1 - alpha[..., None]) + fill * alpha[..., None]

    # ---- colour uniformity: blur the CHROMA hard inside the lawn so
    # the colour is the same all over; texture lives in Y and survives
    Yo = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    chroma = out - Yo[..., None]
    chroma_blur = np.stack([
        np.asarray(Image.fromarray(
            np.clip(chroma[..., c] + 128, 0, 255).astype(np.uint8)
        ).filter(ImageFilter.GaussianBlur(22))).astype(np.float32) - 128.0
        for c in range(3)
    ], axis=-1)
    chroma_new = chroma * 0.32 + chroma_blur * 0.68
    unified = np.clip(Yo[..., None] + chroma_new, 0, 255)
    out = np.where((alpha > 0.5)[..., None], unified, out)

    # ---- smooth blade grain: luminance-only, feathered tile overlaps
    blur_all = np.asarray(
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(3))
    ).astype(np.float32)
    Ydon = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Ydon_b = 0.299 * blur_all[..., 0] + 0.587 * blur_all[..., 1] + 0.114 * blur_all[..., 2]
    residY = np.where(donor, Ydon - Ydon_b, 0.0)
    Hh, Ww = rgb.shape[:2]
    TS, ST2 = 56, 40
    gacc = np.zeros((Hh, Ww), dtype=np.float32)
    gw = np.zeros((Hh, Ww), dtype=np.float32)
    wy = np.clip(np.minimum(np.arange(TS), TS - 1 - np.arange(TS)) / 10.0, 0, 1) ** 0.5
    win = (wy[:, None] * wy[None, :]).astype(np.float32)
    rng = np.random.default_rng(11)
    donor_pts = np.argwhere(donor)
    if len(donor_pts) > 500:
        for ty in range(0, Hh, ST2):
            for tx in range(0, Ww, ST2):
                hh = min(TS, Hh - ty); ww = min(TS, Ww - tx)
                if hh <= 4 or ww <= 4:
                    continue
                cy, cx = donor_pts[rng.integers(0, len(donor_pts))]
                sy = min(max(cy - TS // 2, 0), max(Hh - TS, 0))
                sx = min(max(cx - TS // 2, 0), max(Ww - TS, 0))
                w = win[:hh, :ww]
                gacc[ty:ty + hh, tx:tx + ww] += residY[sy:sy + hh, sx:sx + ww] * w
                gw[ty:ty + hh, tx:tx + ww] += w
        grainY = np.where(gw > 0.01, gacc / np.maximum(gw, 1e-6), 0.0)
        Yo2 = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
        factor = np.clip(1.0 + (grainY * (alpha * 0.9)) / 110.0, 0.82, 1.20)
        out = np.clip(out * factor[..., None], 0, 255)
    # crispness: put the photo's OWN fine blade detail back over the
    # smoothed fill (the previous smooth version washed it out and the
    # lawn read as blurred). Detail = original luminance minus its
    # small blur; added equally to all channels so colour stays even.
    Yo = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Yo_blur = np.asarray(
        Image.fromarray(np.clip(Yo, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(2.5))
    ).astype(np.float32)
    detail = np.clip(Yo - Yo_blur, -40.0, 40.0)
    out = np.clip(out + (detail * (alpha * 0.85))[..., None], 0, 255)
    if strength < 1.0:
        out = rgb * (1 - strength) + out * strength
    dead_in = lawn & masks["dead"]
    stats = {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "grass_pct": round(float(lawn.mean() * 100), 1),
        "healthy_pct": round(float(strict_healthy.mean() * 100), 1),
        "dead_pct": round(float(dead_in.mean() * 100), 1),
        "healthy_tone_hex": _hex(med),
        "healthy_tone_rgb": [int(round(float(c))) for c in med],
        "dead_tone_hex": None,
        "engine_used": engine,
        "segmentation": {"source": "browser-segformer" if lawn_mask is not None else "colour",
                         "model_id": MODEL_ID},
        "method_applied": "full-lawn-replacement-v2-crisp",
        "tone_applied_hex": _hex(target_tone),
        "strength": strength,
        "leftover_px": leftover,
    }
    return {"image": np.clip(out, 0, 255).astype(np.uint8), "stats": stats,
            "grass_mask": lawn, "dead": dead_in}


def _full_recolour(rgb, lawn, tone, strength, engine):
    """
    Photo-true recolour for lawns with (almost) no living grass to
    copy: nothing is pasted in. The new lawn colour is the target
    green; the LIGHT comes from the photo itself - fine local contrast
    (blades, mowing bands, shadow edges) at full strength, broad
    brightness (tree shade, sun falloff) compressed onto the green's
    own level, so a bright straw lawn never forces neon green.
    """
    masks = colour_masks(rgb)
    strict_healthy = masks["healthy"] & lawn
    if int(strict_healthy.sum()) >= 50:
        med = np.median(rgb[strict_healthy], axis=0)
        # scarce green usually hides in shade (dark, grey) - for a
        # "match" tone prefer the SUNLIT healthy blades as reference
        frac_h = float(strict_healthy.sum()) / max(float(lawn.sum()), 1.0)
        if frac_h < 0.10 and str(tone).lower() in ("match", "auto", "match-photo"):
            Yh = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])[strict_healthy]
            thr = float(np.percentile(Yh, 60))
            sunlit = np.zeros_like(strict_healthy)
            ys, xs = np.where(strict_healthy)
            keep = Yh >= thr
            sunlit[ys[keep], xs[keep]] = True
            if int(sunlit.sum()) >= 30:
                med = np.median(rgb[sunlit], axis=0)
    elif int(lawn.sum()) >= 50:
        med = np.median(rgb[lawn], axis=0)
    else:
        med = np.array([90.0, 124.0, 56.0])
    target = parse_tone(tone, med)
    toneY = float(0.299 * target[0] + 0.587 * target[1] + 0.114 * target[2])
    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Yu8 = np.clip(Y, 0, 255).astype(np.uint8)
    Ysmall = np.asarray(
        Image.fromarray(Yu8).filter(ImageFilter.GaussianBlur(15))
    ).astype(np.float32)
    detail = np.clip(Y / np.maximum(Ysmall, 1.0), 0.55, 1.7)
    BR = max(30, rgb.shape[1] // 10)
    Ybig = np.asarray(
        Image.fromarray(Yu8).filter(ImageFilter.GaussianBlur(BR))
    ).astype(np.float32)
    medY = float(np.median(Y[lawn])) if int(lawn.sum()) > 50 else 140.0
    large = np.clip(Ybig / max(medY, 1.0), 0.45, 1.9)
    large_c = large ** 0.45
    newY = toneY * large_c * detail
    base = np.clip(target[None, None, :] * (newY / max(toneY, 1.0))[..., None], 0, 255)
    hard, alpha = _clean_mask(lawn)
    out = rgb * (1 - alpha[..., None]) + base * alpha[..., None]
    if strength < 1.0:
        out = rgb * (1 - strength) + out * strength
    dead_in = lawn & masks["dead"]
    stats = {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "grass_pct": round(float(lawn.mean() * 100), 1),
        "healthy_pct": round(float(strict_healthy.mean() * 100), 1),
        "dead_pct": round(float(dead_in.mean() * 100), 1),
        "healthy_tone_hex": _hex(med),
        "healthy_tone_rgb": [int(round(float(c))) for c in med],
        "dead_tone_hex": None,
        "engine_used": engine,
        "segmentation": {"source": "browser-segformer", "model_id": MODEL_ID},
        "method_applied": "full-lawn-recolour-v3",
        "tone_applied_hex": _hex(target),
        "strength": strength,
        "leftover_px": 0,
    }
    return {"image": np.clip(out, 0, 255).astype(np.uint8), "stats": stats,
            "grass_mask": lawn, "dead": dead_in}


# ------------------------------------------------------- Fresh grass textures
# Real lawn photos (Pexels, free licence - see textures/TEXTURES.md)
# bundled as base64 chunks (GitHub push caps single files ~128KB).
# Full Lawn lays one of these over the lawn: real blades, not a colour
# shift of the old grass. Tiled with random flips/rotations and feathered
# seams, scaled by perspective (smaller far away, bigger close up), and
# re-lit from the photo's own broad sun/shade so it sits in the scene.
TEX_DIR = os.path.join(os.path.dirname(__file__), "textures")
_TEX_CACHE: dict = {}


def _load_texture(key: str):
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]
    arr = None
    try:
        names = sorted(
            (f for f in os.listdir(TEX_DIR) if f.startswith(key + ".b64.")),
            key=lambda f: int(f.rsplit(".", 1)[1]),
        )
        if names:
            raw = b"".join(
                open(os.path.join(TEX_DIR, f), "rb").read() for f in names
            )
            arr = np.asarray(
                Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
            ).astype(np.float32)
    except Exception:
        arr = None
    _TEX_CACHE[key] = arr
    return arr


def _tile_band(tex, hh, W, T, rng):
    """Tile tex over a (hh, W) strip: random flips/rotations per tile,
    feathered overlap-add, so no seams or visible repetition."""
    acc = np.zeros((hh, W, 3), dtype=np.float32)
    wacc = np.zeros((hh, W), dtype=np.float32)
    step = max(24, int(T * 0.66))
    ramp = max(8, T // 6)
    for ty in range(-T // 3, hh, step):
        for tx in range(-T // 3, W, step):
            tile = tex
            k = int(rng.integers(0, 4))
            if k:
                tile = np.rot90(tile, k)
            if bool(rng.integers(0, 2)):
                tile = np.flip(tile, axis=1)
            tile = np.asarray(
                Image.fromarray(np.clip(tile, 0, 255).astype(np.uint8)).resize(
                    (T, T), Image.LANCZOS
                )
            ).astype(np.float32)
            y0, y1 = max(ty, 0), min(ty + T, hh)
            x0, x1 = max(tx, 0), min(tx + T, W)
            if y1 <= y0 or x1 <= x0:
                continue
            oy0, ox0 = y0 - ty, x0 - tx
            thh, tww = y1 - y0, x1 - x0
            wy = np.ones(thh, dtype=np.float32)
            wx = np.ones(tww, dtype=np.float32)
            if thh > 2 * ramp:
                wy[:ramp] = np.linspace(0, 1, ramp)
                wy[-ramp:] = np.linspace(1, 0, ramp)
            if tww > 2 * ramp:
                wx[:ramp] = np.linspace(0, 1, ramp)
                wx[-ramp:] = np.linspace(1, 0, ramp)
            win = (wy[:, None] * wx[None, :]).astype(np.float32)
            acc[y0:y1, x0:x1] += (
                tile[oy0:oy0 + thh, ox0:ox0 + tww] * win[..., None]
            )
            wacc[y0:y1, x0:x1] += win
    return acc / np.maximum(wacc, 1e-6)[..., None]


def _texture_fill(rgb, lawn, tex_key, tone, tex_arr=None):
    """Fresh-grass texture laid over the lawn, perspective-scaled and
    re-lit from the photo's own light. Returns the lit texture image
    (full frame; only the lawn area is meaningful) or None. When the
    user uploads their own grass sample, tex_arr carries it and the
    bundled texture is ignored."""
    tex = tex_arr if tex_arr is not None else _load_texture(tex_key)
    if tex is None or int(lawn.sum()) < 50:
        return None
    masks = colour_masks(rgb)
    strict_healthy = masks["healthy"] & lawn
    H, W = rgb.shape[:2]
    ys, _ = np.where(lawn)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    rng = np.random.default_rng(11)
    NB = 12
    facc = np.zeros((H, W, 3), dtype=np.float32)
    fw = np.zeros((H, W), dtype=np.float32)
    edges = np.linspace(y0, y1, NB + 1).astype(int)
    for bi in range(NB):
        by0, by1 = int(edges[bi]), int(edges[bi + 1])
        if by1 <= by0:
            continue
        frac = ((by0 + by1) / 2 - y0) / max(y1 - y0, 1)
        # Donor photos are close-ups: at real-estate photo distance the
        # blades must be SMALL (a few px), or the lawn reads as a giant
        # pasted close-up. Tile ~5% of image width far away, ~10% close.
        T = max(28, int(W * (0.05 + 0.05 * frac)))
        sy0, sy1 = max(0, by0 - 16), min(H, by1 + 16)
        strip = _tile_band(tex, sy1 - sy0, W, T, rng)
        w = np.ones(sy1 - sy0, dtype=np.float32)
        if bi > 0:
            w[:16] = np.linspace(0, 1, 16)
        if bi < NB - 1:
            w[-16:] = np.linspace(1, 0, 16)
        facc[sy0:sy1] += strip * w[:, None, None]
        fw[sy0:sy1] += w[:, None]
    filled = facc / np.maximum(fw, 1e-6)[..., None]
    # re-light: impose the photo's broad sun/shade on the donor texture
    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    BR = max(30, W // 10)
    Ybig = np.asarray(
        Image.fromarray(np.clip(Y, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(BR))
    ).astype(np.float32)
    tY = 0.299 * filled[..., 0] + 0.587 * filled[..., 1] + 0.114 * filled[..., 2]
    tYbig = np.asarray(
        Image.fromarray(np.clip(tY, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(BR))
    ).astype(np.float32)
    ratio = np.clip(Ybig / np.maximum(tYbig, 1.0), 0.55, 1.7)
    lit = np.clip(filled * ratio[..., None], 0, 255)
    donor_med = np.median(tex.reshape(-1, 3), axis=0)
    target = donor_med
    if str(tone).lower() not in ("match", "auto", "match-photo", ""):
        target = parse_tone(tone, donor_med)
        scale = np.clip(target / np.maximum(donor_med, 1.0), 0.5, 1.8)
        lit = np.clip(lit * scale[None, None, :], 0, 255)
    return lit


def _hybrid_grass(rgb, lawn, tex_key, tone, strength, engine, mix=0.45,
                  tex_arr=None):
    """Hybrid: the photo's own recoloured grass (structure, mowing
    variation, light) blended with fresh-grass texture (density, new
    look). Pure texture alone degenerated into a flat carpet at real
    photo distance; pure recolour was 'just adding colour'. The blend
    keeps the lawn reading as THIS lawn, only thicker and newer.
    When the user uploads their own grass sample, tex_arr IS the
    texture - just that grass, nothing bundled. Falls back to pure
    recolour if the texture cannot be loaded."""
    rec = _full_recolour(rgb, lawn, tone, 1.0, engine)
    lit = _texture_fill(rgb, lawn, tex_key, tone, tex_arr=tex_arr)
    if lit is None:
        if strength < 1.0:
            img = rgb * (1 - strength) + rec["image"] * strength
            rec = dict(rec)
            rec["image"] = np.clip(img, 0, 255).astype(np.uint8)
        return rec
    masks = colour_masks(rgb)
    strict_healthy = masks["healthy"] & lawn
    blend = rec["image"].astype(np.float32) * (1 - mix) + lit * mix
    hard, alpha = _clean_mask(lawn)
    out = rgb * (1 - alpha[..., None]) + blend * alpha[..., None]
    if strength < 1.0:
        out = rgb * (1 - strength) + out * strength
    dead_in = lawn & masks["dead"]
    stats = {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "grass_pct": round(float(lawn.mean() * 100), 1),
        "healthy_pct": round(float(strict_healthy.mean() * 100), 1),
        "dead_pct": round(float(dead_in.mean() * 100), 1),
        "healthy_tone_hex": rec["stats"]["healthy_tone_hex"],
        "healthy_tone_rgb": rec["stats"]["healthy_tone_rgb"],
        "dead_tone_hex": None,
        "engine_used": engine,
        "segmentation": {"source": "browser-segformer", "model_id": MODEL_ID},
        "method_applied": "full-lawn-hybrid",
        "grass_type": "custom" if tex_arr is not None else tex_key,
        "tone_applied_hex": rec["stats"]["tone_applied_hex"],
        "strength": strength,
        "leftover_px": 0,
    }
    return {"image": np.clip(out, 0, 255).astype(np.uint8), "stats": stats,
            "grass_mask": lawn, "dead": dead_in}


def repair_full(rgb: np.ndarray, lawn_mask: np.ndarray | None = None,
                tone="match", strength: float = 1.0,
                grass="lush", ref_tex=None) -> dict:
    """
    Full Lawn router: hybrid (see _hybrid_grass) - the photo's own
    recoloured grass blended with fresh-grass texture. Pure texture
    alone read as a flat carpet at photo distance; pure recolour was
    'just adding colour'. Recolour (v3) is the fallback when no
    texture is requested or it fails to load.
    """
    rgb_f = rgb.astype(np.float32)
    masks = colour_masks(rgb_f)
    engine = "full-lawn-ai"
    if lawn_mask is None:
        lawn = masks["grass_colour"]
        engine = "full-lawn-colourmask"
    else:
        lawn = lawn_mask.astype(bool)
    g = str(grass or "lush").lower()
    if ref_tex is not None:
        return _hybrid_grass(rgb_f, lawn, g, tone, strength, engine,
                             tex_arr=ref_tex)
    if g in ("lush", "fine", "mowed"):
        return _hybrid_grass(rgb_f, lawn, g, tone, strength, engine)
    return _full_recolour(rgb_f, lawn, tone, strength, engine)


# ------------------------------------------------------------------ HTTP plumbing (shared by handlers)
def health_payload() -> dict:
    return {
        "status": "ok",
        "service": "grass-replacement-ai-agent",
        "deployment": "vercel-only",
        "hf_token_configured": bool(os.environ.get("HF_TOKEN")),
        "segmentation": "segformer-api when HF_TOKEN set, else colour-fallback",
        "model_id": MODEL_ID,
        "gemini_configured": bool(_gemini_key()),
        "gemini_model": GEMINI_MODEL,
        "gemini_fallback_model": GEMINI_FALLBACK_MODEL,
    }


def grass_headers(stats: dict) -> dict:
    """Stats mirrored into X-Grass-* headers (the frontend reads these)."""
    return {
        "X-Grass-Engine": str(stats.get("engine_used")),
        "X-Grass-Grass-Pct": str(stats.get("grass_pct")),
        "X-Grass-Healthy-Pct": str(stats.get("healthy_pct")),
        "X-Grass-Dead-Pct": str(stats.get("dead_pct")),
        "X-Grass-Tone": str(stats.get("tone_applied_hex") or stats.get("healthy_tone_hex")),
        "X-Grass-Method": str(stats.get("method_applied", "analyze")),
    }


def handle_analyze(body: bytes) -> tuple[dict, dict]:
    req = json.loads(body.decode("utf-8"))
    rgb = load_rgb(decode_image_field(req["image"]))
    result = analyze(rgb)
    mask_png = png_bytes((result["grass_mask"] * 255).astype(np.uint8))
    dead_png = png_bytes((result["dead"] * 255).astype(np.uint8))
    payload = dict(result["stats"])
    payload["mask"] = data_url(mask_png)
    payload["dead_mask"] = data_url(dead_png)
    return payload, grass_headers(result["stats"])


def handle_repair(body: bytes) -> tuple[dict, dict]:
    req = json.loads(body.decode("utf-8"))
    rgb = load_rgb(decode_image_field(req["image"]))
    try:
        strength = float(req.get("strength", 1.0))
    except (TypeError, ValueError):
        strength = 1.0
    strength = min(1.0, max(0.0, strength))
    # AI lawn mask supplied by the browser (SegFormer in Transformers.js)?
    lawn = None
    if req.get("lawn_mask"):
        try:
            mim = Image.open(io.BytesIO(decode_image_field(req["lawn_mask"]))).convert("L")
            if mim.size != (rgb.shape[1], rgb.shape[0]):
                mim = mim.resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)
            cand = np.asarray(mim) > 127
            frac = float(cand.mean())
            healthy_in = int((colour_masks(rgb.astype(np.float32))["healthy"] & cand).sum())
            if 0.005 < frac <= 1.0 and healthy_in >= 200:
                lawn = cand
        except Exception:
            lawn = None
    # User-supplied grass sample: use JUST that grass as the texture.
    ref_tex = None
    if req.get("grass_image"):
        try:
            ref = Image.open(
                io.BytesIO(decode_image_field(req["grass_image"]))
            ).convert("RGB")
            w, h = ref.size
            s = min(w, h)
            ref = ref.crop(((w - s) // 2, (h - s) // 2,
                            (w + s) // 2, (h + s) // 2)).resize(
                                (640, 640), Image.LANCZOS)
            ref_tex = np.asarray(ref).astype(np.float32)
        except Exception:
            ref_tex = None
    if str(req.get("mode", "")).lower() == "full":
        result = repair_full(
            rgb, lawn, tone=req.get("tone", "match"), strength=strength,
            grass=req.get("grass", "lush"), ref_tex=ref_tex,
        )
    elif lawn is not None:
        result = repair_v2(
            rgb, lawn, tone=req.get("tone", "match"), strength=strength
        )
    else:
        result = repair(
            rgb,
            mode=str(req.get("mode", "auto")),
            tone=req.get("tone", "match"),
            strength=strength,
        )
        if req.get("lawn_mask"):
            result["stats"]["mask_rejected"] = True
    payload = {"image": data_url(png_bytes(result["image"])), "stats": result["stats"]}
    return payload, grass_headers(result["stats"])


def _gemini_key() -> str | None:
    """Her Vercel var was first added as GEMINI_API_KY (typo) - accept both."""
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KY")


# ------------------------------------------------------- Nano Banana Pro edit
def _gemini_prompt(tone) -> str:
    if isinstance(tone, str) and tone.startswith("#"):
        phrase = ("in the green shade " + tone +
                  ", consistent with the photo's light")
    else:
        phrase = GEMINI_TONE_PHRASES.get(str(tone), GEMINI_TONE_PHRASES["match"])
    return (
        "Edit this photo. Replace ONLY the dead, dry, brown or patchy grass "
        "areas with realistic, healthy green grass " + phrase + ". The new "
        "grass must blend seamlessly with the existing lawn: same grass-blade "
        "texture and density, the same mowing stripes if present, and the "
        "same shadows, sunlight and perspective. Do not change anything else "
        "in the photo - keep the house, driveway, paths, fences, trees, sky "
        "and every other object exactly the same. Photorealistic result, "
        "natural daylight, sharp detail, no blur, no cartoon look."
    )


def _prepare_upload(raw: bytes) -> tuple[bytes, str]:
    """Return (bytes, mime) for the Gemini call, shrinking huge uploads."""
    try:
        im = Image.open(io.BytesIO(raw))
        fmt = (im.format or "PNG").upper()
    except Exception:
        return raw, "image/png"
    mime = "image/jpeg" if fmt in ("JPEG", "JPG") else "image/png"
    if len(raw) <= 6_500_000:
        return raw, mime
    im = im.convert("RGB")
    if max(im.size) > 2048:
        im.thumbnail((2048, 2048), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue(), "image/jpeg"


def _gemini_call(model: str, upload: bytes, mime: str, tone, key: str,
                 opener=None) -> str:
    """One generateContent call for `model`; returns the image data URL."""
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + model + ":generateContent"
    )
    gen_cfg: dict = {"responseModalities": ["IMAGE"]}
    if "flash-image" not in model:
        gen_cfg["imageConfig"] = {"imageSize": "2K"}
    body = {
        "contents": [{
            "parts": [
                {"text": _gemini_prompt(tone)},
                {"inlineData": {
                    "mimeType": mime,
                    "data": base64.b64encode(upload).decode(),
                }},
            ],
        }],
        "generationConfig": gen_cfg,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(request, timeout=GEMINI_TIMEOUT_S) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            err = json.loads(exc.read().decode("utf-8"))
            detail = err.get("error", {}).get("message", "") or ""
        except Exception:
            pass
        raise RuntimeError(
            "Gemini API error (HTTP %s)%s"
            % (exc.code, (": " + detail) if detail else "")
        ) from exc
    for cand in result.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data") or {}
            data = inline.get("data")
            if data:
                out_mime = (inline.get("mimeType") or inline.get("mime_type")
                            or "image/png")
                return "data:%s;base64,%s" % (out_mime, data)
    raise RuntimeError("Gemini returned no image - please try again.")


def gemini_edit(raw: bytes, tone="match", api_key: str | None = None,
                opener=None) -> tuple[str, str]:
    """Send the photo to a Gemini image model; return (data URL, model used).

    Tries the configured model first (Nano Banana Pro by default); on a
    quota/billing error (HTTP 429/403) it retries with the Flash image
    model, whose free tier often still has image quota.
    """
    key = api_key if api_key is not None else _gemini_key()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set on the server yet - add it in the "
            "Vercel project settings to enable AI Realistic mode."
        )
    upload, mime = _prepare_upload(raw)
    models = [GEMINI_MODEL]
    if GEMINI_FALLBACK_MODEL != GEMINI_MODEL:
        models.append(GEMINI_FALLBACK_MODEL)
    last_err: Exception | None = None
    for model in models:
        try:
            return _gemini_call(model, upload, mime, tone, key, opener), model
        except RuntimeError as exc:
            last_err = exc
            if "HTTP 429" in str(exc) or "HTTP 403" in str(exc):
                continue  # quota/billing on this model - try the next one
            raise
    raise RuntimeError(
        "Both Gemini image models are out of quota on this API key "
        "(Pro and Flash). Last error: %s" % (last_err,)
    )


def handle_repair_ai(body: bytes) -> tuple[dict, dict]:
    req = json.loads(body.decode("utf-8"))
    raw = decode_image_field(req["image"])
    rgb = load_rgb(raw)
    stats = dict(analyze(rgb, use_api=False)["stats"])
    image_url, model_used = gemini_edit(raw, tone=req.get("tone", "match"))
    stats["engine_used"] = (
        "nano-banana-pro" if "pro" in model_used else "nano-banana-flash"
    )
    stats["method_applied"] = "ai-edit"
    stats["model_id"] = model_used
    payload = {"image": image_url, "stats": stats}
    return payload, grass_headers(stats)


# ------------------------------------------------- free AI edit (HF, beta)
HF_EDIT_MODELS = [
    "timbrooks/instruct-pix2pix",
    "runwayml/stable-diffusion-inpainting",
    "stabilityai/stable-diffusion-2-inpainting",
]
HF_EDIT_TIMEOUT_S = 55
HF_EDIT_PROMPTS = {
    "match": "make the dead brown dry grass lush green and healthy",
    "emerald": "make the dead brown dry grass rich emerald green and healthy",
    "deep-forest": "make the dead brown dry grass deep forest green and healthy",
    "kentucky-blue": "make the dead brown dry grass blue-green and healthy",
    "golden-dry": "make the dry grass a healthy warm golden green",
    "lush": "make the dead brown dry grass lush vivid green and healthy",
}
HF_INPAINT_PROMPT = (
    "lush healthy green grass, photorealistic lawn grass texture, "
    "natural daylight"
)


def _dilate(mask: np.ndarray, iters: int = 3) -> np.ndarray:
    m = mask.astype(bool)
    for _ in range(iters):
        d = m.copy()
        d[1:, :] |= m[:-1, :]; d[:-1, :] |= m[1:, :]
        d[:, 1:] |= m[:, :-1]; d[:, :-1] |= m[:, 1:]
        m = d
    return m


def hf_edit_image(raw: bytes, tone="match", mask_png: bytes | None = None,
                  token: str | None = None, opener=None) -> tuple[str, str]:
    """Free generative edit via the HF Inference router.

    Tries an instruction-edit model, then SD inpainting models fed with
    the dead-patch mask. Returns (image data URL, model id). Raises
    RuntimeError listing every model's own error message.
    """
    token = token if token is not None else os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set on the server.")
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if max(im.size) > 768:
        im.thumbnail((768, 768), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()
    mask_b64 = base64.b64encode(mask_png).decode() if mask_png else None
    if isinstance(tone, str) and tone.startswith("#"):
        prompt = "make the dead brown dry grass green with tone " + tone
    else:
        prompt = HF_EDIT_PROMPTS.get(str(tone), HF_EDIT_PROMPTS["match"])
    open_fn = opener or urllib.request.urlopen
    errors = []
    for model in HF_EDIT_MODELS:
        if "inpainting" in model:
            if not mask_b64:
                continue
            payload = {
                "inputs": {"image": img_b64, "mask_image": mask_b64},
                "parameters": {"prompt": HF_INPAINT_PROMPT},
            }
        else:
            payload = {
                "inputs": img_b64,
                "parameters": {
                    "prompt": prompt,
                    "num_inference_steps": 25,
                    "guidance_scale": 7.5,
                    "image_guidance_scale": 1.25,
                },
            }
        url = "https://router.huggingface.co/hf-inference/models/" + model
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with open_fn(req, timeout=HF_EDIT_TIMEOUT_S) as resp:
                data = resp.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:200]
            except Exception:
                pass
            errors.append("%s -> HTTP %s: %s" % (model.split("/")[-1], exc.code, detail))
            continue
        except Exception as exc:
            errors.append("%s -> %s" % (model.split("/")[-1], type(exc).__name__))
            continue
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return "data:image/png;base64," + base64.b64encode(data).decode(), model
        if data[:2] == b"\xff\xd8":
            return "data:image/jpeg;base64," + base64.b64encode(data).decode(), model
        try:
            err = json.loads(data.decode("utf-8"))
            errors.append("%s -> %s" % (model.split("/")[-1], str(err)[:200]))
        except Exception:
            errors.append("%s -> unexpected response" % model.split("/")[-1])
    raise RuntimeError("HF free AI edit failed - " + " | ".join(errors))


def handle_repair_hf(body: bytes) -> tuple[dict, dict]:
    req = json.loads(body.decode("utf-8"))
    raw = decode_image_field(req["image"])
    rgb = load_rgb(raw)
    analysis = analyze(rgb, use_api=False)
    stats = dict(analysis["stats"])
    dead = analysis["dead"]
    mask_png = None
    if dead is not None and int(dead.sum()) > 50:
        mask_arr = (_dilate(dead) * 255).astype(np.uint8)
        mask_png = png_bytes(mask_arr)
    image_url, model_used = hf_edit_image(
        raw, tone=req.get("tone", "match"), mask_png=mask_png
    )
    stats["engine_used"] = (
        "hf-instruct-pix2pix" if "instruct" in model_used else "hf-inpainting"
    )
    stats["method_applied"] = "ai-edit-free"
    stats["model_id"] = model_used
    payload = {"image": image_url, "stats": stats}
    return payload, grass_headers(stats)
