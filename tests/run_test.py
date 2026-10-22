"""
End-to-end test against a running server (or in-process via TestClient).

Usage:
    .venv/bin/python tests/run_test.py [photo_path]

Writes:
    ~/workspace/your_files/grass-test/python-repair.png
    ~/workspace/your_files/grass-test/python-before-after.png
and prints the stats returned by /analyze and /repair.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DEFAULT_PHOTO = os.path.expanduser(
    "~/workspace/user/media_library/image/f5/"
    "f53ef064cc5910a4c0ab81c03367dd92a1e7ca96b43e60b78571ab9597ac8aef.png"
)
OUT_DIR = os.path.expanduser("~/workspace/your_files/grass-test")


def main() -> None:
    from fastapi.testclient import TestClient
    from PIL import Image

    from app.main import app

    photo = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PHOTO
    client = TestClient(app)

    print("GET /health ->", client.get("/health").json())

    with open(photo, "rb") as fh:
        r = client.post("/analyze", files={"file": ("test.png", fh, "image/png")})
    print("POST /analyze ->", r.status_code)
    stats = r.json()
    for k in list(stats):
        if k.endswith("_base64"):
            stats[k] = f"<{len(stats[k])} chars>"
    print(json.dumps(stats, indent=2))

    with open(photo, "rb") as fh:
        r = client.post(
            "/repair",
            files={"file": ("test.png", fh, "image/png")},
            data={"mode": "repair", "tone": "match", "strength": "1.0"},
        )
    print("POST /repair ->", r.status_code, r.headers.get("content-type"))
    print("X-Grass-Stats:", r.headers.get("X-Grass-Stats"))

    os.makedirs(OUT_DIR, exist_ok=True)
    repaired_path = os.path.join(OUT_DIR, "python-repair.png")
    with open(repaired_path, "wb") as fh:
        fh.write(r.content)

    before = Image.open(photo).convert("RGB")
    after = Image.open(repaired_path).convert("RGB")
    comp = Image.new("RGB", (before.width * 2 + 8, before.height), (255, 255, 255))
    comp.paste(before, (0, 0))
    comp.paste(after, (before.width + 8, 0))
    comp.save(os.path.join(OUT_DIR, "python-before-after.png"))
    print("saved:", repaired_path, "and python-before-after.png")


if __name__ == "__main__":
    main()
