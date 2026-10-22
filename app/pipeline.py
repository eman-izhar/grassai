"""
Colour / texture pipeline for the Grass Replacement AI Agent.

This is the verified engine from the October 2026 tests on Eman's
test photo (612x408, healthy grass 76.2%, dead straw ~23%):

* Healthy grass vs dead-straw separation in HSV space.
* The matched green is *sampled from the photo itself*
  (median healthy RGB was 90, 124, 56 on the test photo).
* Plain recolour of straw patches looks neon/flat — verified.
  The working repair fills dead patches with **real grass texture
  mirrored from the same row** of the same photo (same perspective
  scale and light), darkened / adapted to the local brightness,
  with feathered edges and green islands preserved.
* Leftover pixels (no healthy donor in any flip) can be finished
  with OpenCV inpainting when OpenCV is available.

When SegFormer is available, its grass-area mask is intersected /
unioned with this module's colour grass mask (see ``analyze``) —
the model decides *where ground/grass is*, the colour logic decides
*which of it is dead*.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

try:  # OpenCV is used for morphology + inpainting when present
    import cv2  # type: ignore

    HAS_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None
    HAS_CV2 = False


# ---------------------------------------------------------------- helpers
def _hsv(rgb: np.ndarray):
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("HSV")
    hsv = np.asarray(im).astype(np.float32)
    return hsv[..., 0] * 360.0 / 255.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0


def _hex(rgb) -> str:
    return "#%02X%02X%02X" % tuple(int(round(float(c))) for c in rgb)


def _parse_tone(tone: str | None, matched: np.ndarray) -> np.ndarray:
    if not tone or tone.lower() in ("match", "auto", "match-photo"):
        return matched.copy()
    t = tone.strip()
    if t.startswith("#") and len(t) == 7:
        return np.array([int(t[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
    presets = {
        "emerald": (30, 140, 60), "deep-forest": (30, 107, 46),
        "kentucky-blue": (62, 122, 52), "golden-dry": (120, 138, 62),
        "lush": (46, 139, 46),
    }
    if t.lower() in presets:
        return np.array(presets[t.lower()], dtype=np.float32)
    return matched.copy()


def _clean_mask(mask_bool: np.ndarray, feather: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """Return (hard_bool, soft_alpha 0..1) with specks removed and edges feathered."""
    m = Image.fromarray((mask_bool * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MedianFilter(5))
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(3))
    hard = np.asarray(m) > 127
    soft = np.asarray(m.filter(ImageFilter.GaussianBlur(feather))).astype(np.float32) / 255.0
    soft = np.clip((soft - 0.2) / 0.6, 0, 1)
    return hard, soft


# ---------------------------------------------------------------- colour masks
def colour_masks(rgb: np.ndarray) -> dict:
    """Healthy / dead / any-grass masks from colour alone (verified thresholds)."""
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h, s, v = _hsv(rgb)
    healthy = (G > R + 5) & (G >= B + 8) & (h > 65) & (h < 175) & (s > 0.18)
    dead = (R >= G - 5) & (G > B + 10) & (h > 22) & (h < 68) & (s > 0.12) & (s < 0.75) & (v > 0.25) & (~healthy)
    dead2 = (R > B + 25) & (G > B + 15) & (h >= 20) & (h < 70) & (v > 0.45) & (~healthy) & (R >= G - 12)
    pale = (R > B + 18) & (G > B + 8) & (h >= 15) & (h < 78) & (v > 0.5) & (~healthy) & (s < 0.35) & (R > G - 18)
    dead_all = dead | dead2 | pale
    return {"healthy": healthy, "dead": dead_all, "grass_colour": healthy | dead_all}


# ---------------------------------------------------------------- analyze
def analyze(rgb: np.ndarray, use_model: bool = True) -> dict:
    """
    Full analysis. Tries SegFormer first (when use_model); falls back
    to the colour pipeline. Returns stats + masks + engine info.
    """
    rgb = rgb.astype(np.float32)
    masks = colour_masks(rgb)
    healthy, dead = masks["healthy"], masks["dead"]
    engine_info = {"engine_used": "colour", "model_id": None}

    grass_mask = masks["grass_colour"]
    if use_model:
        try:
            from . import segmentation

            model_mask, info = segmentation.segment(rgb)
            engine_info = info
            # Ground truth union: model finds ground/grass areas the
            # colour pass may miss (soil, very dry grass); colour finds
            # grass texture the 512px model may smooth over. Dead
            # patches only count inside the union grass area.
            grass_mask = model_mask | masks["grass_colour"]
            dead = dead & grass_mask
            healthy = healthy & grass_mask
        except Exception as exc:
            engine_info = {"engine_used": "colour", "model_error": str(exc)}

    total = rgb.shape[0] * rgb.shape[1]
    med_healthy = (
        np.median(rgb[healthy], axis=0) if healthy.sum() > 50 else np.array([90.0, 124.0, 56.0])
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
        "opencv_available": HAS_CV2,
    }
    return {"stats": stats, "grass_mask": grass_mask, "healthy": healthy, "dead": dead,
            "matched_tone": med_healthy}


# ---------------------------------------------------------------- repair
def repair(rgb: np.ndarray, mode: str = "repair", tone: str | None = "match",
           strength: float = 1.0, use_model: bool = True,
           inpaint_leftover: bool = True) -> dict:
    """
    mode: 'recolor' | 'repair' (dead-patch texture fill) | 'auto'
          (auto -> repair when dead patches >= 2% of frame, else recolor)
    tone: 'match' | '#RRGGBB' | preset name
    strength: 0..1 blend of the fix
    """
    rgb = rgb.astype(np.float32)
    a = analyze(rgb, use_model=use_model)
    healthy, dead = a["healthy"], a["dead"]
    target = _parse_tone(tone, a["matched_tone"])
    dead_pct = a["stats"]["dead_pct"]
    if mode == "auto":
        mode = "repair" if dead_pct >= 2.0 else "recolor"

    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Yblur = np.asarray(
        Image.fromarray(Y.astype(np.uint8)).filter(ImageFilter.GaussianBlur(18))
    ).astype(np.float32)

    if mode == "recolor":
        # Recolour the whole grass mask, preserving per-pixel light/texture.
        hard, alpha = _clean_mask(a["grass_mask"])
        ratio = np.clip(Yblur / max(float(np.median(Yblur[a["grass_mask"]])) if a["grass_mask"].any() else 120.0, 1.0), 0.55, 1.45)
        base = target[None, None, :] * ratio[..., None]
        out = rgb * (1 - alpha[..., None]) + base * alpha[..., None]
        method = "recolor"
    else:
        # ---- Dead Patch Repair: same-row mirrored texture donors ----
        hard, alpha = _clean_mask(dead)
        # interior cleanup: inside a dilated dead core, non-healthy -> full fill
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

        # Tint donor texture toward the chosen tone (no-op-ish for 'match'):
        # scale donor so its median inside the fill matches the target.
        fill_area = (alpha > 0.5) & (use1 | use2 | use3)
        if fill_area.sum() > 50:
            donor_med = np.median(fill[fill_area], axis=0)
            tint = np.clip(target / np.maximum(donor_med, 1.0), 0.75, 1.35)
            # 'match' should keep the donor's natural colour: tint == ~1 when
            # donor_med ~= matched tone, so only apply the excess.
            if tone and tone.lower() not in ("match", "auto", "match-photo"):
                fill = np.clip(fill * tint[None, None, :], 0, 255)

        # Local brightness adaptation (patch in shade stays darker).
        F_L = 0.299 * fill[..., 0] + 0.587 * fill[..., 1] + 0.114 * fill[..., 2]
        Fblur = np.asarray(
            Image.fromarray(np.clip(F_L, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(18))
        ).astype(np.float32)
        adj = np.clip((Yblur + 30) / (Fblur + 30), 0.86, 1.14)
        fill = np.clip(fill * adj[..., None], 0, 255)

        out = rgb * (1 - alpha[..., None]) + fill * alpha[..., None]

        # Leftover pixels: OpenCV inpainting over the already-repaired image,
        # using a small mask of the leftover spots inside the dead area.
        if rest.any():
            if inpaint_leftover and HAS_CV2:
                img_u8 = np.clip(out, 0, 255).astype(np.uint8)
                mask_u8 = (rest * 255).astype(np.uint8)
                out = cv2.inpaint(cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR), mask_u8, 3,
                                  cv2.INPAINT_TELEA)
                out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32)
                leftover_method = "opencv-inpaint"
            else:
                # textured recolour fallback for leftovers
                Yd = Y
                scale = np.clip(Yd / 150.0, 0.6, 1.25)
                fill_rest = np.clip(target[None, None, :] * 0.95 * scale[..., None], 0, 255)
                out[rest] = out[rest] * 0.3 + fill_rest[rest] * 0.7
                leftover_method = "textured-recolor"
        else:
            leftover_method = None
        method = "dead-patch-repair"
        a["stats"]["leftover_px"] = int(rest.sum())
        a["stats"]["leftover_method"] = leftover_method

    out = rgb * (1 - strength) + out * strength if strength < 1.0 else out
    a["stats"]["method_applied"] = method
    a["stats"]["tone_applied_hex"] = _hex(target)
    a["stats"]["strength"] = strength
    return {"image": np.clip(out, 0, 255).astype(np.uint8), "stats": a["stats"],
            "grass_mask": a["grass_mask"], "dead": dead}
