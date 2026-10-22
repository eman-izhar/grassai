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
    from app._grass import handle_analyze, handle_repair, health_payload
except ImportError:  # running inside the package directory directly
    from _grass import handle_analyze, handle_repair, health_payload

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="Grass Replacement AI Agent")


@app.get("/")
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
