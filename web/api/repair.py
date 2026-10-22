"""Vercel serverless function: POST /api/repair

Body (JSON): {"image": "<base64 or data-url>",
              "mode": "repair|recolor|auto",
              "tone": "match|#RRGGBB|preset-name",
              "strength": 0..1}
Returns {"image": "data:image/png;base64,...", "stats": {...}};
stats are mirrored in X-Grass-* response headers.
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _grass import handle_repair  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload, headers = handle_repair(self.rfile.read(length))
            self._send(200, payload, headers)
        except Exception as exc:
            self._send(400, {"error": str(exc)}, {})

    def _send(self, code, payload, extra_headers):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        for k, v in extra_headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass
