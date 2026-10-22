"""Legacy per-file function - superseded.

The API now lives in the single Vercel entrypoint app (app/main.py,
declared in pyproject.toml [tool.vercel]). This module intentionally
exports no `app`/`handler` so it is not picked up as an entrypoint.
"""
