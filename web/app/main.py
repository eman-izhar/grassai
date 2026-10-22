"""Grass Replacement AI Agent - the single Vercel Python entrypoint.

Vercel's current Python runtime deploys ONE entrypoint app per project
(declared in pyproject.toml as [tool.vercel] entrypoint = "app.main:app").
All API routes live on this FastAPI instance:

  GET  /api/health   -> service + engine status
  POST /api/analyze  -> grass mask + stats JSON
  POST /api/repair   -> repaired PNG (data-url) + stats JSON

The bare variants (/health, /analyze, /repair) are registered too, in case
the platform strips the /api prefix before invoking the app.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from app._grass import (
        handle_analyze,
        handle_repair,
        handle_repair_ai,
        handle_repair_hf,
        health_payload,
    )
except ImportError:  # running inside the package directory directly
    from _grass import (
        handle_analyze,
        handle_repair,
        handle_repair_ai,
        handle_repair_hf,
        health_payload,
    )

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

app = FastAPI(title="Grass Replacement AI Agent")

_FAVICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
    "<text y='.9em' font-size='90'>\U0001F33F</text></svg>"
)


@app.get("/favicon.ico")
def favicon():
    # Without this, browsers' automatic /favicon.ico request 404s in the
    # console even though the app itself works fine.
    return Response(content=_FAVICON_SVG, media_type="image/svg+xml")

_INDEX = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html"
)


@app.get("/")
def home():
    # The single entrypoint app receives every request, so it serves the
    # frontend page itself at the root instead of the health payload.
    with open(_INDEX, encoding="utf-8") as fh:
        return HTMLResponse(fh.read())


@app.get("/api/health")
@app.get("/health")
def health():
    return health_payload()


@app.post("/api/analyze")
@app.post("/analyze")
async def analyze(request: Request):
    try:
        payload, headers = handle_analyze(await request.body())
        return JSONResponse(content=payload, headers=headers)
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})


@app.post("/api/repair")
@app.post("/repair")
async def repair(request: Request):
    try:
        payload, headers = handle_repair(await request.body())
        return JSONResponse(content=payload, headers=headers)
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})


@app.post("/api/repair-ai")
@app.post("/repair-ai")
async def repair_ai(request: Request):
    try:
        payload, headers = handle_repair_ai(await request.body())
        return JSONResponse(content=payload, headers=headers)
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})


@app.post("/api/repair-hf")
@app.post("/repair-hf")
async def repair_hf(request: Request):
    try:
        payload, headers = handle_repair_hf(await request.body())
        return JSONResponse(content=payload, headers=headers)
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
