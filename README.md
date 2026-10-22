# Grass Replacement AI Agent — Python Backend

Detects grass in a real-estate photo, finds the dead / straw patches
inside the lawn, and repairs them with real grass texture taken from
the same photo (same row = same perspective and light), matched to
the photo's own healthy green.

This is the Python AI version of the Grass Replacement Agent. The
browser (JavaScript) version is the demo; this backend is the
quality engine.

## How it works

1. **Segmentation — SegFormer (primary)**
   `nvidia/segformer-b0-finetuned-ade-512-512` (ADE20k, CPU) finds
   grass / field / earth / ground areas. Label IDs are read from the
   model's own config, not hard-coded.
2. **Colour logic (always runs)**
   Inside the grass area, HSV thresholds separate *healthy* grass
   from *dead straw* (including pale, low-saturation straw). The
   replacement tone is the median healthy green sampled from the
   photo itself — not a fixed green.
3. **Repair**
   - `recolor` — for faded-but-alive grass: shifts hue/saturation to
     the healthy tone, preserving each pixel's light and texture.
     (Verified: recolour *alone* on dead straw looks neon/flat.)
   - `repair` — for dead patches: fills them with real grass texture
     mirrored from the same row of the same photo, adapted to local
     brightness, feathered edges, green islands preserved. Leftover
     spots with no healthy donor are finished with OpenCV inpainting.
   - `auto` — repair if dead patches are ≥ 2% of the frame, else recolor.
4. **Honest fallback**
   If SegFormer cannot be downloaded/run on the host, the API falls
   back to the colour pipeline and says so: every response carries
   `engine_used` (`segformer` or `colour`) in its stats.

## API

| Endpoint | What |
|---|---|
| `GET /health` | `{status, segmentation: {configured_engine, model_id, model_loaded, load_error}, opencv_available}` |
| `POST /analyze` | multipart `file`, optional form `use_model=true/false` → JSON stats (`grass_pct`, `healthy_pct`, `dead_pct`, `healthy_tone_hex`, `engine_used`, …) + `mask_png_base64` + `dead_mask_png_base64` |
| `POST /repair` | multipart `file` + form `mode=recolor\|repair\|auto`, `tone=match\|#RRGGBB\|preset`, `strength=0..1`, `use_model` → repaired **PNG**; stats JSON in the `X-Grass-Stats` response header |

CORS is open (`*`) so a Vercel frontend on any domain can call it.

## Run locally

```bash
cd grass-ai-python
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install -r requirements.txt
cp .env.example .env
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 7860
# first /analyze or /repair call downloads the SegFormer model (~15 MB
# of weights, plus the one-time torch install) and caches it in HF_HOME
```

Test it:

```bash
curl http://localhost:7860/health
curl -F file=@photo.jpg http://localhost:7860/analyze
curl -F file=@photo.jpg -F mode=repair -F tone=match -o repaired.png http://localhost:7860/repair
```

## Deploy

**Vercel cannot run this backend** (no persistent Python ML runtime,
torch + model do not fit its serverless limits). Deploy in two parts:

### 1. Backend — pick one host

**Option A: Hugging Face Spaces (free CPU tier, easiest for ML)**
1. Create a Space → SDK: **Docker** → push this folder (its
   `Dockerfile` is already set up; Spaces uses port 7860).
2. (Optional) add `HF_TOKEN` in the Space's secrets.
3. Your API URL becomes `https://<your-username>-<space-name>.hf.space`.

**Option B: Render or Railway**
1. New Web Service from this repo/folder → environment: **Docker**
   (both auto-detect the `Dockerfile`).
2. Set env vars from `.env.example` (`SEG_ENGINE=auto`).
3. Note the public URL, e.g. `https://grass-ai.onrender.com`.
   Free tiers sleep when idle — the first photo after a nap can take
   ~1 minute while the service (and model) wakes up.

### 2. Frontend — Vercel
Deploy the Grass Replacement web tool (the existing JS agent page)
on Vercel as a static site, and point it at the backend:

```js
// frontend config
const BACKEND_URL = "https://<your-backend-url>";  // no trailing slash
// analyze:  POST  ${BACKEND_URL}/analyze   (FormData: file)
// repair:   POST  ${BACKEND_URL}/repair    (FormData: file, mode, tone, strength)
```

Set `BACKEND_URL` as a Vercel environment variable
(`NEXT_PUBLIC_BACKEND_URL` if the frontend is Next.js) so changing
hosts never means editing code.

### 3. Future changes (the workflow Eman asked for)
1. Tell Muse the change ("stronger green", "also fix dirt areas", …).
2. Muse edits this project (pipeline / API) and re-tests on a photo.
3. Redeploy:
   - **Git-based hosts (HF Spaces / Render / Railway):** push the
     commit → the host rebuilds and redeploys automatically on the
     **same URL**.
   - **Frontend:** push → Vercel auto-redeploys on the **same URL**.
   Users never see the link change.

## Limitations (honest)

- SegFormer-B0 at 512px is a *small* model: it is good at "where is
  the ground/grass", weak at fine edges. The colour logic + brush in
  the frontend remain the quality backstop.
- CPU inference is seconds-to-tens-of-seconds per photo depending on
  host; a GPU host is faster but paid.
- Texture-donor repair needs *some* healthy grass in the photo.
  A lawn that is 100% dirt needs generative inpainting — a planned
  next step, not in this version.
- Free hosts sleep / have ~1–2 GB–few GB RAM; torch + the model need
  roughly 1.5–2 GB. If a free host OOMs, set `SEG_ENGINE=colour` to
  run the (still fully working) colour engine with far less RAM.
