"""Loopback-only static preview of the public staging site."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import mimetypes
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent / "site"
FILES = frozenset(("index.html", "style.css", "release.css", "app.js", "evidence.json", "favicon.svg",
                   "lab.html", "lab.css", "lab-ui.js", "lab-worker.js", "lab-engine.js", "synthetic-example.csv",
                   *("illustrations/" + n + ".png" for n in ("normal", "background", "lesions", "proliferative"))))
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; "
       "worker-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        name = urlsplit(self.path).path.removeprefix("/") or "index.html"
        if name not in FILES:
            self.send_error(404)
            return
        data = (ROOT / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(name)[0] or "application/octet-stream")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Local V1.2 preview http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
