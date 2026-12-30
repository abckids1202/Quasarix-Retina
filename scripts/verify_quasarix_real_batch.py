"""Exercise the local API on a small, previously used development sample. No test access."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

from quasarix.development import index
from quasarix.engine import ROOT, MODEL_HASH, digest

def main():
    records = index()
    chosen = []
    for grade in range(5):
        candidates = [r for r in records if r['grade'] == grade]
        # Stable selection across available sources, with no patient identifiers exported.
        sources = sorted({r['source'] for r in candidates})
        for source in sources[:2]:
            chosen.append(next(r for r in candidates if r['source'] == source))
    boundary = 'quasarix-' + uuid.uuid4().hex
    parts = []
    def field(name, value):
        parts.extend([f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                      str(value).encode(), b'\r\n'])
    labels = ['image_path,reference_grade,source_id']
    for i, row in enumerate(chosen):
        data = row['_path'].read_bytes()
        if digest(data) != row['_sha']:
            raise ValueError('Development image checksum mismatch')
        name = f'sample_{i:02d}.jpg'
        parts.extend([f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode(),
                      data, b'\r\n'])
        labels.append(f"{name},{row['grade']},{row['source']}")
    field('labels', '\n'.join(labels))
    field('role', 'development')
    parts.append(f'--{boundary}--\r\n'.encode())
    with tempfile.TemporaryDirectory(prefix='quasarix-real-qa-') as tmp:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        env = {**os.environ, 'QUASARIX_DATA': tmp}
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'quasarix.server:app', '--host', '127.0.0.1',
                                   '--port', str(port)], cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, creationflags=flags)
        base = f'http://127.0.0.1:{port}/api/'
        def request(path, data=None, headers=None, method=None):
            req = urllib.request.Request(base+path, data=data, headers=headers or {}, method=method)
            with urllib.request.urlopen(req, timeout=60) as response:
                return json.load(response)
        try:
            for _ in range(100):
                try:
                    if request('health')['ready']: break
                except OSError: pass
                if server.poll() is not None: raise RuntimeError('QA server exited')
                time.sleep(.2)
            else: raise RuntimeError('QA server did not become ready')
            job = request('validate', b''.join(parts), {'Content-Type': 'multipart/form-data; boundary='+boundary})
            if job['preflight']['eligible'] != len(chosen) or job['unmatched_labels']:
                raise AssertionError('Preflight mismatch')
            request('runs/'+job['id']+'/start', b'', method='POST')
            for _ in range(600):
                result = request('runs/'+job['id'])
                if result['status'] != 'running': break
                time.sleep(.2)
            if result['status'] != 'complete': raise AssertionError('Batch did not complete')
            deltas = [abs(r['score']-ref['score']) for r,ref in zip(result['cases'],chosen)]
            if max(deltas) > .0001: raise AssertionError(f'Saved-score mismatch: {max(deltas)}')
            if any(r['prediction'] != ref['prediction'] for r,ref in zip(result['cases'],chosen)):
                raise AssertionError('Prediction mismatch')
            m = result['metrics']
            report = {'status':'passed','role':'reused_development','n':len(chosen),
                      'grade_counts':job['preflight']['grade_counts'],
                      'sources':sorted({r['source'] for r in chosen}),
                      'max_saved_score_delta':max(deltas), 'confusion':m['confusion'],
                      'accuracy':m['accuracy'], 'model_sha256':MODEL_HASH,
                      'test_evaluated':False, 'scope':'Small development parity check; not independent validation'}
            out=ROOT/'docs/evidence/quasarix-real-batch-qa-20261228.json'
            out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
            print(json.dumps(report,indent=2))
        finally:
            server.terminate()
            try: server.wait(timeout=10)
            except subprocess.TimeoutExpired: server.kill(); server.wait()

if __name__=='__main__': main()
