"""Exercise process interruption and resume with synthetic inputs in a temporary store."""
import io
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

def main():
    with tempfile.TemporaryDirectory(prefix="quasarix-recovery-") as temp:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        env = {**os.environ, "QUASARIX_DATA": str(Path(temp)/"runs")}
        proc = None
        def request(path, data=None, content_type=None):
            headers = {"Content-Type": content_type} if content_type else {}
            req = urllib.request.Request(base+path, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as response:
                return response.read()
        def get(path):
            return json.loads(request(path))
        def launch():
            p = subprocess.Popen([sys.executable, "-m", "uvicorn", "quasarix.server:app",
                "--host", "127.0.0.1", "--port", str(port), "--log-level", "error"],
                cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            for _ in range(300):
                if p.poll() is not None:
                    raise RuntimeError("Local test server exited during startup")
                try:
                    get("/api/health")
                    return p
                except OSError:
                    time.sleep(.1)
            p.terminate()
            p.wait()
            raise RuntimeError("Local test server did not start")
        def stop(p):
            if p and p.poll() is None:
                p.terminate()
                p.wait(timeout=15)
        try:
            proc = launch()
            identity = get("/api/build")["build_id"]
            boundary = "quasarix"+uuid.uuid4().hex
            chunks = []
            rng = random.Random(42)
            n = 100
            for i in range(n):
                buf = io.BytesIO()
                Image.frombytes("RGB", (64,64), rng.randbytes(64*64*3)).save(buf, format="PNG")
                chunks.extend([f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="case{i}.png"\r\nContent-Type: image/png\r\n\r\n'.encode(),buf.getvalue(),b"\r\n"])
            labels = "image_path,reference_grade,source_id\n"+"\n".join(f"case{i}.png,{i%5},synthetic" for i in range(n))
            chunks.extend([f'--{boundary}\r\nContent-Disposition: form-data; name="labels"\r\n\r\n{labels}\r\n--{boundary}--\r\n'.encode()])
            job = json.loads(request("/api/validate", b"".join(chunks), "multipart/form-data; boundary="+boundary))
            path = "/api/runs/"+job["id"]
            request(path+"/start", b"")
            for _ in range(1200):
                running = get(path)
                scored = [c for c in running["cases"] if c["status"]=="scored"]
                if scored and len(scored)<n:
                    break
                if running["status"] != "running":
                    raise RuntimeError("Run completed before interruption could be tested")
                time.sleep(.02)
            else:
                raise RuntimeError("Timed out waiting for partial scores")
            stop(proc)
            proc = launch()
            recovered = get(path)
            if recovered["status"] != "interrupted" or get("/api/build")["build_id"] != identity:
                raise AssertionError("Restart did not recover the same build")
            saved = {c["case_id"]:c["score"] for c in recovered["cases"] if c["status"]=="scored"}
            if not saved:
                raise AssertionError("No persisted scores")
            request(path+"/resume", b"")
            for _ in range(1200):
                done = get(path)
                if done["status"] != "running":
                    break
                time.sleep(.05)
            if done["status"] != "complete" or done["metrics"]["labeled_scored"] != n:
                raise AssertionError("Resume did not complete the labeled batch")
            if any(c["score"] != saved[c["case_id"]] for c in done["cases"] if c["case_id"] in saved):
                raise AssertionError("Previously saved scores changed")
            for fmt in ("csv","json","html","metrics","manifest"):
                if not request(path+"/export?format="+fmt):
                    raise AssertionError("Empty export: "+fmt)
            print(json.dumps({"status":"pass","build_id":identity,"synthetic_cases":n,
                "scores_preserved":len(saved),"exports":["csv","json","html","metrics","manifest"],
                "network":"loopback only","locked_test_accessed":False}, indent=2))
        finally:
            stop(proc)

if __name__ == "__main__":
    main()
