"""Vercel serverless function: POST /api/repair (FastAPI app entrypoint).

Body (JSON): {"image": "<base64 or data-url>",
              "mode": "repair|recolor|auto",
              "tone": "match|#RRGGBB|preset-name",
              "strength": 0..1}
Returns {"image": "data:image/png;base64,...", "stats": {...}};
stats are mirrored in X-Grass-* response headers.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from _grass import handle_repair  # noqa: E402

app = FastAPI()


@app.post("/")
@app.post("/api/repair")
async def repair(request: Request):
    try:
        payload, headers = handle_repair(await request.body())
        return JSONResponse(content=payload, headers=headers)
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
