"""Local blinded review for qualified graders. Does not change source labels."""
import argparse
import csv
import hashlib
import html
import json
import os
import re
import secrets
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

GRADES = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR", "Ungradable"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--screen", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--reviews", type=Path, required=True)
    p.add_argument("--reviewer-id", required=True, help="Pseudonymous identifier, e.g. grader1")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", a.reviewer_id):
        raise ValueError("Use a short pseudonymous reviewer identifier.")
    root = a.raw_root.resolve()
    raw = {}
    for r in read_csv(a.screen):
        if r["screen_status"] != "candidate":
            continue
        path = Path(r["raw_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Raw image outside the approved source directory.")
        raw[r["sha256"]] = path
    images = []
    for r in read_csv(a.sample):
        match = re.fullmatch(r"images/fdr_([0-9a-f]{64})\.jpg", r["relative_path"])
        if not match or match.group(1) not in raw:
            raise ValueError("Sample does not match the screened source.")
        images.append((match.group(1), raw[match.group(1)]))
    if not images or len({h for h, _ in images}) != len(images):
        raise ValueError("Empty sample or duplicate review images.")
    a.reviews.mkdir(parents=True, exist_ok=True)
    log = a.reviews / f"reviews-{a.reviewer_id}.csv"
    done = {r["image_sha256"] for r in read_csv(log)} if log.exists() else set()
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def allowed(self):
            return self.headers.get("Host") in (f"127.0.0.1:{a.port}", f"localhost:{a.port}")

        def send(self, code, content, kind="text/html; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if not self.allowed():
                return self.send(403, b"Forbidden", "text/plain")
            url = urlparse(self.path)
            if url.path.startswith("/image/"):
                try:
                    i = int(url.path.rsplit("/", 1)[-1])
                    if not 0 <= i < len(images):
                        raise ValueError()
                    h, path = images[i]
                    if file_sha(path) != h:
                        raise ValueError()
                    return self.send(200, path.read_bytes(), "image/jpeg")
                except (ValueError, OSError):
                    return self.send(404, b"Image unavailable", "text/plain")
            if url.path != "/":
                return self.send(404, b"Not found", "text/plain")
            try:
                requested = int(parse_qs(url.query).get("index", ["0"])[0])
            except ValueError:
                return self.send(400, b"Invalid index", "text/plain")
            pending = [i for i in range(max(0, requested), len(images)) if images[i][0] not in done]
            if not pending:
                pending = [i for i in range(len(images)) if images[i][0] not in done]
            if not pending:
                return self.send(200, b"Review complete. You may close this tab.")
            i = pending[0]
            buttons = "".join(f'<button name="grade" value="{g}">{html.escape(label)}</button>'
                              for g, label in enumerate(GRADES))
            page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Blinded retinal review</title>
            <style>body{{font:16px system-ui;background:#17202b;color:#fff;margin:24px}} img{{max-width:100%;max-height:72vh;object-fit:contain}}
            button,a{{font:inherit;padding:10px;margin:4px}} a{{color:#a9d8ff}} .panel{{margin:12px 0}}</style></head>
            <body><h1>Blinded retinal review</h1><p>Reviewed {len(done)} of {len(images)}. Grade this image independently using the study protocol.</p>
            <div><img src="/image/{i}" alt="Fundus image"></div>
            <p><a href="/image/{i}" target="_blank" rel="noopener">Open original resolution</a></p>
            <form method="post" action="/grade"><input type="hidden" name="token" value="{token}">
            <input type="hidden" name="index" value="{i}"><div class="panel">{buttons}</div></form>
            <a href="/?index={i+1}">Skip for now</a><p>Source and model labels are hidden. Records are saved locally.</p></body></html>"""
            self.send(200, page.encode())

        def do_POST(self):
            if not self.allowed() or self.path != "/grade":
                return self.send(403, b"Forbidden", "text/plain")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError()
                form = parse_qs(self.rfile.read(length).decode(), strict_parsing=True)
                if not secrets.compare_digest(form["token"][0], token):
                    raise ValueError()
                i, grade = int(form["index"][0]), int(form["grade"][0])
                if not 0 <= i < len(images) or not 0 <= grade < len(GRADES):
                    raise ValueError()
                h = images[i][0]
                if h in done:
                    raise ValueError()
                exists = log.exists()
                with log.open("a", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    if not exists:
                        w.writerow(["image_sha256", "reviewer_id", "grade", "reviewed_at_utc"])
                    w.writerow([h, a.reviewer_id, grade, datetime.now(timezone.utc).isoformat()])
                    f.flush()
                    os.fsync(f.fileno())
                done.add(h)
            except (ValueError, KeyError, UnicodeError):
                return self.send(400, b"Invalid or already recorded review", "text/plain")
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()

    server = HTTPServer(("127.0.0.1", a.port), Handler)
    print(f"Local review: http://127.0.0.1:{a.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
