"""Vercel serverless function: POST /api/analyze (FastAPI app entrypoint).

Body (JSON): {"image": "<base64 or data-url>", ...}
Returns stats JSON (+ grass mask data-url); stats mirrored in X-Grass-* headers.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from _grass import handle_analyze  # noqa: E402

app = FastAPI()


@app.post("/")
@app.post("/api/analyze")
async def analyze(request: Request):
    try:
        payload, headers = handle_analyze(await request.body())
        return JSONResponse(content=payload, headers=headers)
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
