"""Serve the overview page locally and persist edits from its Ideas view.

GET  /api/ideas  -> contents of src/landcover/ideas.json
PUT  /api/ideas  -> validate and atomically overwrite src/landcover/ideas.json
Everything else is served as static files from the overview directory.
Binds to 127.0.0.1 only.
"""

import argparse
import json
import os
import tempfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
IDEAS = REPO / "src" / "landcover" / "ideas.json"
MAX_BODY_BYTES = 1_000_000
REQUIRED_FIELDS = ("id", "title", "status", "added")
ALLOWED_STATUS = {"later", "now", "note", "done", "dropped"}


def validate_ideas(payload: object) -> list[dict[str, str]]:
    if not isinstance(payload, list):
        raise ValueError("expected a JSON list")
    seen: set[str] = set()
    for item in payload:
        if not isinstance(item, dict) or set(item) != set(REQUIRED_FIELDS):
            raise ValueError(f"each idea needs exactly the fields {REQUIRED_FIELDS}")
        if not all(isinstance(item[k], str) and item[k].strip() for k in REQUIRED_FIELDS):
            raise ValueError("all fields must be non-empty strings")
        if item["status"] not in ALLOWED_STATUS:
            raise ValueError(f"status must be one of {sorted(ALLOWED_STATUS)}")
        if item["id"] in seen:
            raise ValueError(f"duplicate id {item['id']}")
        seen.add(item["id"])
    return payload


def write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


class Handler(SimpleHTTPRequestHandler):
    def _send_json(self, status: int, body: str) -> None:
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path.split("?")[0].endswith("/api/ideas"):
            self._send_json(200, IDEAS.read_text())
        else:
            super().do_GET()

    def do_PUT(self) -> None:
        if not self.path.split("?")[0].endswith("/api/ideas"):
            self._send_json(404, '"not found"')
            return
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= MAX_BODY_BYTES:
            self._send_json(413, '"bad body size"')
            return
        try:
            ideas = validate_ideas(json.loads(self.rfile.read(length)))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, json.dumps(str(exc)))
            return
        write_atomic(IDEAS, json.dumps(ideas, indent=1, ensure_ascii=False) + "\n")
        self._send_json(200, '"ok"')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=REPO / "outputs" / "dataset_overview")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not (args.dir / "index.html").exists():
        raise SystemExit(f"{args.dir / 'index.html'} missing — run scripts/build_dataset_overview.py first")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(args.dir)))
    print(f"http://localhost:{args.port}/index.html  (ideas → {IDEAS.relative_to(REPO)})")
    server.serve_forever()


if __name__ == "__main__":
    main()
