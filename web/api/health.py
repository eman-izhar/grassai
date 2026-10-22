"""Vercel serverless function: GET /api/health (FastAPI app entrypoint)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI  # noqa: E402

from _grass import health_payload  # noqa: E402

app = FastAPI()


@app.get("/")
@app.get("/api/health")
def health():
    return health_payload()
