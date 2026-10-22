# Grass Replacement AI Agent — Vercel-only (FREE) version

One Vercel project serves everything:

- `index.html` — single-file frontend (no build step). It calls the
  Python API first; if the API errors (cold start, quota, offline),
  it falls back automatically to a built-in JavaScript engine in the
  browser, so the page never just fails.
- `api/health.py` — `GET /api/health` (status + whether HF_TOKEN is set)
- `api/analyze.py` — `POST /api/analyze` → stats + grass/dead mask data URLs
- `api/repair.py` — `POST /api/repair` → repaired PNG (as a data URL) + stats
- `api/_grass.py` — shared engine (underscore prefix: not a route).
  Stdlib + numpy + Pillow only — the same verified colour/texture
  pipeline as the FastAPI backend at the repo root.

Request format (both POST endpoints):

```json
{ "image": "<base64 or data-url>", "mode": "repair|recolor|auto",
  "tone": "match|#RRGGBB|emerald|deep-forest|kentucky-blue|golden-dry|lush",
  "strength": 0.0 }
```

Stats are returned in the JSON body **and** mirrored in `X-Grass-*`
response headers (engine, grass %, dead %, tone, method).

## Segmentation

If the `HF_TOKEN` environment variable is set, `_grass.py` calls the
Hugging Face Inference API for `nvidia/segformer-b0-finetuned-ade-512-512`
and unions the model's lawn mask (labels matching grass/field/land/
earth/ground/lawn) with the colour mask → responses report
`engine_used: "segformer-api"`.

On ANY failure (no token, timeout, non-200, bad payload) it falls
back to the colour engine and reports `engine_used: "colour-fallback"`
— honestly labelled, never faked. The token is never logged.

## Deploy (one time, ~5 minutes, in the Vercel dashboard)

1. Push this repo to GitHub (already done: `eman-izhar/grassai`).
2. Vercel → **Add New → Project** → import `eman-izhar/grassai`.
3. **Root Directory = `web`** ← important; framework preset: Other /
   no build command, no output directory override.
4. (For SegFormer AI) **Settings → Environment Variables** → add
   `HF_TOKEN` = a Hugging Face *read* token, created at
   <https://huggingface.co/settings/tokens>. Without it the site
   still works with the colour engine.
5. Deploy. Test `https://<your-project>.vercel.app/api/health`.

Free-plan notes: `vercel.json` declares `maxDuration: 60` for the
API functions — the highest sensible value on the free (Hobby) plan.
Uploads are downscaled to max 1600 px inside the functions to stay
within serverless time/memory limits.

## Future changes

Edit the files in `web/` (or ask Muse) → `git push` to
`eman-izhar/grassai` → **Vercel auto-redeploys the same URL**.
Nothing else to touch; the HF Space / Docker backend at the repo
root is the separate full-power version and is not used by this
deployment.
