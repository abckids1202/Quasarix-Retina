from __future__ import annotations
import csv, io, json, os, threading, uuid, html, hashlib, re, time, shutil, unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .engine import Engine, decode, digest, metrics, MODEL_HASH, MODEL_VERSION, THRESHOLD, ROOT

app = FastAPI(title="Quasarix Retina", docs_url=None, redoc_url=None)
from .development import router as development_router, score_analysis
app.include_router(development_router)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1","localhost"])
BASE = Path(os.environ.get("QUASARIX_DATA", str(Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "QuasarixRetina" / "runs")))
lock = threading.Lock()
control_lock = threading.Lock()
engine = None
jobs = {}

@lru_cache(maxsize=1)
def build_identity():
    """Fingerprint the local code and compiled assets served by this process."""
    code={name:digest((ROOT/"quasarix"/name).read_bytes())
          for name in ("server.py","development.py","engine.py")}
    dist=ROOT/"workstation"/"dist"
    assets={p.relative_to(dist).as_posix():digest(p.read_bytes())
            for p in sorted(dist.rglob("*")) if p.is_file()} if dist.is_dir() else {}
    def fingerprint(value):
        return digest(json.dumps(value,sort_keys=True,separators=(",",":")).encode())
    identity={"api_sha256":code,"ui_sha256":fingerprint(assets) if assets else None,
              "model_sha256":MODEL_HASH,"threshold":THRESHOLD}
    return {**identity,"build_id":fingerprint(identity)}

@app.get("/api/build")
def build():
    return build_identity()

@lru_cache(maxsize=1)
def known_hashes():
    base=Path(os.environ.get("LOCALAPPDATA",str(Path.home())))/"RetinaBench/binary-v2-manifests"
    path=base/"train_val.csv"
    pin="e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2"
    if not path.is_file() or digest(path.read_bytes())!=pin: return None
    with path.open(encoding="utf-8-sig",newline="") as f:
        return {r["sha256"]:r["split"] for r in csv.DictReader(f) if r["split"] in ("train","val")}

def illustrations():
    return json.loads((ROOT/"mobile/app/src/main/assets/cases/index.json").read_text(encoding="utf-8"))

@app.get("/api/illustrations")
def list_illustrations():
    return [{k:r.get(k) for k in ("id","attribution","license","license_url","source_url","changes","reference_description")}
            for r in illustrations()]

@app.get("/api/illustrations/{id}/image")
def illustration_image(id: str):
    item=next((r for r in illustrations() if r["id"]==id),None)
    if not item: raise HTTPException(404)
    path=ROOT/"mobile/app/src/main/assets/cases"/item["file"]
    data=path.read_bytes()
    if digest(data)!=item["sha256"]: raise HTTPException(409,"Illustration checksum mismatch")
    return Response(data,media_type="image/png")

@app.middleware("http")
async def origin_guard(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.headers.get("sec-fetch-site")=="cross-site":
        return JSONResponse({"detail":"Cross-site requests are blocked"},status_code=403)
    if request.method=="POST" and request.url.path=="/api/validate":
        length=request.headers.get("content-length")
        if not length or not length.isdigit():
            return JSONResponse({"detail":"A content length is required"},status_code=411)
        if int(length)>155*1024*1024:
            return JSONResponse({"detail":"Upload exceeds the local limit"},status_code=413)
    same_origin = str(request.base_url).rstrip("/") if request.url.hostname in ("127.0.0.1","localhost") else None
    if request.method != "GET" and origin and origin != same_origin and origin not in ("http://localhost:5173","http://127.0.0.1:5173"):
        return JSONResponse({"detail":"Untrusted origin"}, status_code=403)
    response=await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
    return response

def get_engine():
    global engine
    with lock:
        if engine is None:
            engine = Engine()
    return engine

def save(job):
    folder = BASE / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "run.tmp"
    temp.write_text(json.dumps(job, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(folder / "run.json")

def load(id):
    if len(id)!=32 or any(c not in "0123456789abcdef" for c in id):
        raise HTTPException(404)
    if id in jobs: return jobs[id]
    p = BASE / id / "run.json"
    if not p.is_file(): raise HTTPException(404)
    job=json.loads(p.read_text(encoding="utf-8"))
    if job["status"]=="running":
        job["status"]="interrupted"
        job.pop("cancel_requested",None)
        job["metrics"]=metrics(job["cases"])
        job["progress"]=progress(job)
        save(job)
    jobs[id]=job
    return job

@app.on_event("startup")
def recover_interrupted_runs():
    # One local server owns this run directory. Never restart inference automatically.
    if not BASE.exists(): return
    for path in BASE.glob("*/run.json"):
        if not re.fullmatch(r"[0-9a-f]{32}",path.parent.name) or path.is_symlink(): continue
        try:
            job=json.loads(path.read_text(encoding="utf-8"))
            if job.get("id")==path.parent.name and job.get("status")=="running":
                job["status"]="interrupted"
                job.pop("cancel_requested",None)
                job["metrics"]=metrics(job["cases"])
                job["progress"]=progress(job)
                save(job)
        except (ValueError,OSError,KeyError):
            continue

def progress(job):
    cases=job["cases"]
    total=sum(r["status"]!="rejected" for r in cases)
    done=sum(r["status"] in ("scored","failed") for r in cases)
    elapsed=max(0,time.time()-job.get("started_at",time.time())) if job.get("started_at") else 0
    recent=max(0,done-job.get("initial_processed",0))
    rate=recent/elapsed if elapsed and recent else None
    return {"total":total,"processed":done,"elapsed_seconds":elapsed,"images_per_second":rate,
            "remaining_seconds":(total-done)/rate if rate else None}

def normalize_relative_path(value):
    if not isinstance(value,str): raise ValueError("Invalid relative path")
    value=unicodedata.normalize("NFC",value).replace("\\","/")
    if not value or value.startswith("/") or ":" in value: raise ValueError("Invalid relative path")
    parts=[]
    for part in value.split("/"):
        if part in ("", "."): continue
        if part=="..": raise ValueError("Invalid relative path")
        parts.append(part)
    if not parts: raise ValueError("Invalid relative path")
    return "/".join(parts).casefold()

def resolve_reference_labels(upload_paths, refs):
    """Resolve exact paths first; use basename only when unique on both sides."""
    upload_counts=Counter(path for path in upload_paths if path is not None)
    uploads_by_basename=defaultdict(list)
    refs_by_basename=defaultdict(list)
    for index,path in enumerate(upload_paths):
        if path is not None: uploads_by_basename[path.rsplit("/",1)[-1]].append(index)
    for path in refs: refs_by_basename[path.rsplit("/",1)[-1]].append(path)

    matches=[{"ref":None,"match":"unmatched"} for _ in upload_paths]
    used=set()
    ambiguous_refs=set()
    for index,path in enumerate(upload_paths):
        if path is None:
            matches[index]["match"]="invalid_path"
        elif upload_counts[path]>1:
            matches[index]["match"]="ambiguous"
            if path in refs: ambiguous_refs.add(path)
            ambiguous_refs.update(refs_by_basename[path.rsplit("/",1)[-1]])
        elif path in refs:
            matches[index]={"ref":refs[path],"match":"exact_path"}
            used.add(path)

    for index,path in enumerate(upload_paths):
        if matches[index]["match"]!="unmatched": continue
        basename=path.rsplit("/",1)[-1]
        candidates=refs_by_basename.get(basename,[])
        if not candidates: continue
        if len(candidates)==1 and len(uploads_by_basename[basename])==1 and candidates[0] not in used:
            ref_path=candidates[0]
            matches[index]={"ref":refs[ref_path],"match":"unique_basename"}
            used.add(ref_path)
        else:
            matches[index]["match"]="ambiguous"
            ambiguous_refs.update(candidates)

    summary={"exact_path":sum(m["match"]=="exact_path" for m in matches),
             "unique_basename":sum(m["match"]=="unique_basename" for m in matches),
             "ambiguous_uploads":sum(m["match"]=="ambiguous" for m in matches),
             "unmatched_uploads":sum(m["match"]=="unmatched" for m in matches),
             "ambiguous_labels":len(ambiguous_refs-used),
             "unmatched_labels":len(refs)-len(used)}
    return matches,summary

def parse_reference_labels(labels):
    refs={}
    reader=csv.DictReader(io.StringIO(labels.lstrip("\ufeff")))
    if not reader.fieldnames or not {"image_path","reference_grade"}.issubset(reader.fieldnames):
        raise HTTPException(400,"CSV requires image_path and reference_grade")
    if len(reader.fieldnames)!=len(set(reader.fieldnames)):
        raise HTTPException(400,"CSV has duplicate column names")
    for row in reader:
        try: key=normalize_relative_path((row.get("image_path") or "").strip())
        except ValueError as exc: raise HTTPException(400,"Invalid CSV image_path") from exc
        grade=(row.get("reference_grade") or "").strip()
        if grade and grade not in ("0","1","2","3","4"):
            raise HTTPException(400,"Invalid reference grade")
        grade_value=int(grade) if grade else None
        if key in refs:
            if refs[key]["grade"]!=grade_value:
                raise HTTPException(400,"Conflicting reference grades for normalized CSV image_path")
            raise HTTPException(400,"Duplicate CSV image_path after normalization")
        group=(row.get("patient_group") or "").strip()
        refs[key]={"grade":grade_value,"source":(row.get("source_id") or "unspecified")[:80],
                   "group":hashlib.sha256(group.encode()).hexdigest() if group else ""}
    return refs

@app.get("/api/health")
def health():
    try:
        import onnxruntime
        model=ROOT/"mobile/app/src/main/assets/d6.onnx"
        if not model.is_file() or digest(model.read_bytes())!=MODEL_HASH:
            return {"ready":False,"message":"Pinned D6 model is missing or its checksum changed"}
        return {"ready": True, "model":MODEL_VERSION, "sha256":MODEL_HASH, "threshold":THRESHOLD, "research_only":True}
    except ImportError:
        return {"ready":False,"message":"Install onnxruntime in the workstation environment"}

@app.get("/api/development-evidence")
def development_evidence():
    path=ROOT/"docs/evidence/quasarix-development-20261227.json"
    if not path.is_file() or digest(path.read_bytes())!="969ab8a5a08cd95c633eb139d820cd5b732d1145ab644aba8520755e5c2ee05f":
        return {"status":"unavailable"}
    return {"status":"complete",**json.loads(path.read_text(encoding="utf-8"))}

@app.get("/api/research-evidence")
def research_evidence():
    path=ROOT/"docs/evidence/quasarix-research-20261228.json"
    if not path.is_file() or digest(path.read_bytes())!="86e6a82c576bc18e49322733a90887f9e11dfeade9c03aac2456b58afe756d3b":
        return {"status":"unavailable"}
    return {"status":"complete",**json.loads(path.read_text(encoding="utf-8"))}

@app.get("/api/research-doc/{name}")
def research_doc(name: str):
    allowed={"model":"MODEL_CARD.md","evaluation":"EVALUATION_REPORT.md","journey":"PROJECT_JOURNEY.md",
             "qa":"QUASARIX_QA_REPORT.md","audit":"DATA_AUDIT_REPORT.md"}
    if name not in allowed: raise HTTPException(404)
    return PlainTextResponse((ROOT/"docs"/allowed[name]).read_text(encoding="utf-8"))

@app.post("/api/validate")
async def validate(files: list[UploadFile] = File(...), labels: str = Form(""), role: str = Form("demo"), single_grade: str = Form("")):
    if role not in ("demo","development","candidate_external"):
        raise HTTPException(400,"Locked or unsupported dataset role")
    if len(files)>300: raise HTTPException(400,"Maximum 300 images per run")
    if single_grade not in ("","0","1","2","3","4") or (single_grade and (len(files)!=1 or labels.strip())):
        raise HTTPException(400,"A single reference grade requires one image and no CSV")
    if sum(f.size or 0 for f in files)>150*1024*1024:
        raise HTTPException(400,"Maximum combined upload size is 150 MiB")
    if len(labels)>250000: raise HTTPException(400,"Label CSV too large")
    refs=parse_reference_labels(labels) if labels.strip() else {}
    upload_paths=[]
    for f in files:
        try: upload_paths.append(normalize_relative_path(f.filename or ""))
        except ValueError: upload_paths.append(None)
    if refs:
        label_matches,label_summary=resolve_reference_labels(upload_paths,refs)
    else:
        label_matches=[{"ref":None,"match":"not_provided"} for _ in files]
        label_summary={"exact_path":0,"unique_basename":0,"ambiguous_uploads":0,"unmatched_uploads":0,
                       "ambiguous_labels":0,"unmatched_labels":0}
    label_summary={"policy":"normalized exact relative path, then unique basename only when unambiguous",
                   "csv_rows":len(refs),**label_summary}
    id = uuid.uuid4().hex
    folder = BASE / id
    folder.mkdir(parents=True)
    if shutil.disk_usage(folder).free<512*1024*1024:
        folder.rmdir()
        raise HTTPException(507,"At least 512 MiB free disk space is required")
    rows, hashes = [], set()
    path_counts=Counter(path for path in upload_paths if path is not None)
    known=known_hashes()
    total_pixels=0
    for i, f in enumerate(files):
        path=upload_paths[i]
        label_match=label_matches[i]["match"]
        if path is None:
            rows.append({"case_id":f"case_{i:04d}","name":f"case_{i:04d}","status":"rejected","reason":"Invalid path","label_match":"invalid_path"})
            continue
        if path_counts[path]>1:
            rows.append({"case_id":f"case_{i:04d}","name":f"case_{i:04d}","status":"rejected","reason":"Ambiguous normalized path","label_match":"ambiguous"})
            continue
        data = await f.read(10*1024*1024+1)
        ref=label_matches[i]["ref"] or {}
        if single_grade:
            ref={"grade":int(single_grade),"source":"unspecified","group":""}
            label_match="single_grade"
        r = {"case_id":f"case_{i:04d}","name":f"case_{i:04d}","grade":ref.get("grade"),
             "source":ref.get("source","unspecified"),"group":ref.get("group",""),"label_match":label_match}
        try:
            im = decode(data)
            if total_pixels+im.width*im.height>500_000_000:
                raise ValueError("Run exceeds the decoded pixel budget")
            h = digest(data)
            pixels_hash=digest(str(im.size).encode()+im.tobytes())
            if h in hashes or pixels_hash in hashes: raise ValueError("Exact duplicate image")
            hashes.update((h,pixels_hash))
            total_pixels+=im.width*im.height
            # Persist decoded pixels without original EXIF or other image metadata.
            clean = Image.frombytes("RGB",im.size,im.tobytes())
            encoded=io.BytesIO()
            clean.save(encoded,format="PNG")
            stored=encoded.getvalue()
            r.update(status="eligible",original_sha256=h,sha256=digest(stored),width=im.width,height=im.height,
                     known_development_lineage=known.get(h) if known is not None else None,
                     quality_flags=["low_native_resolution"] if min(im.size)<384 else [])
            (folder / (r["case_id"]+".bin")).write_bytes(stored)
        except ValueError as exc:
            r.update(status="rejected",reason=str(exc))
        rows.append(r)
    job = {"id":id,"created":datetime.now(timezone.utc).isoformat(),"role":role,"status":"validated","model":MODEL_VERSION,
           "model_sha256":MODEL_HASH,"preprocess":"rgb-pillow-bilinear-384-scale127.5-v1","threshold":THRESHOLD,
           "config_version":"quasarix-local-v2","unmatched_labels":label_summary["unmatched_labels"],
           "ambiguous_labels":label_summary["ambiguous_labels"],"label_matching":label_summary,
           "known_hash_audit_available":known is not None,"cases":rows}
    job["preflight"]={"selected":len(rows),"eligible":sum(r["status"]=="eligible" for r in rows),
         "rejected":sum(r["status"]=="rejected" for r in rows),
         "unlabeled":sum(r.get("grade") is None for r in rows),
          "unmatched_labels":label_summary["unmatched_labels"],"ambiguous_labels":label_summary["ambiguous_labels"],
         "grade_counts":{str(g):sum(r.get("grade")==g for r in rows) for g in range(5)},
         "known_lineage_matches":sum(bool(r.get("known_development_lineage")) for r in rows)}
    job["dataset_sha256"]=digest(json.dumps([{k:r.get(k) for k in ("original_sha256","grade","source","group")} for r in rows],
                                            sort_keys=True,separators=(",",":")).encode())
    jobs[id]=job
    save(job)
    return job

def run_job(job):
    final_status="failed"
    try:
        model = get_engine()
        for r in job["cases"]:
            if job.get("cancel_requested"): break
            if r["status"] != "eligible": continue
            try:
                data = (BASE / job["id"] / (r["case_id"]+".bin")).read_bytes()
                if digest(data) != r["sha256"]: raise ValueError("Image checksum changed")
                result = model.predict(decode(data, max_bytes=128*1024*1024))
                r.update(result,status="scored")
            except Exception:
                r.update(status="failed",reason="Inference failed")
            save(job)
        final_status = "cancelled" if job.get("cancel_requested") else (
            "partial" if any(r["status"]=="failed" for r in job["cases"]) else "complete")
    except Exception:
        job["error"]="Model could not be loaded"
    job["metrics"]=metrics(job["cases"])
    job["progress"]=progress(job)
    # Publish completion only after the final metrics have been persisted.
    save({**job,"status":final_status})
    job["status"]=final_status

@app.post("/api/runs/{id}/start")
def start(id: str):
    with control_lock:
        job=load(id)
        if job["status"]!="validated": raise HTTPException(409,"Run already started")
        job["status"]="running"
        job["started_at"]=time.time()
        save(job)
        threading.Thread(target=run_job,args=(job,),daemon=True).start()
        return {**job,"progress":progress(job)}

@app.post("/api/runs/{id}/resume")
def resume(id: str):
    with control_lock:
        job=load(id)
        if job["status"] not in ("interrupted","cancelled","partial","failed"):
            raise HTTPException(409,"Only stopped runs can be resumed")
        if job.get("model_sha256")!=MODEL_HASH or job.get("threshold")!=THRESHOLD or job.get("preprocess")!="rgb-pillow-bilinear-384-scale127.5-v1":
            raise HTTPException(409,"Model or preprocessing changed; start a new run")
        for r in job["cases"]:
            if r["status"]=="failed" and r.get("sha256"):
                r["status"]="eligible"
                r.pop("reason",None)
        if not any(r["status"]=="eligible" for r in job["cases"]):
            raise HTTPException(409,"No remaining inputs to process")
        job.pop("cancel_requested",None)
        job.pop("error",None)
        job["status"]="running"
        job["initial_processed"]=sum(r["status"] in ("scored","failed") for r in job["cases"])
        job["started_at"]=time.time()
        save(job)
        threading.Thread(target=run_job,args=(job,),daemon=True).start()
        return {**job,"progress":progress(job)}

@app.post("/api/runs/{id}/cancel")
def cancel(id: str):
    job=load(id)
    if job["status"]=="running":
        job["cancel_requested"]=True
    return {"ok":True}

@app.get("/api/runs/{id}")
def read(id: str):
    job=load(id)
    return {**job,"progress":progress(job)} if job["status"]=="running" else job

@app.get("/api/runs/{id}/analysis")
def run_analysis(id: str):
    return score_analysis(load(id)["cases"])

@app.get("/api/runs/{id}/image/{case}")
def image(id: str, case: str):
    job=load(id)
    r=next((r for r in job["cases"] if r["case_id"]==case and "sha256" in r),None)
    if not r: raise HTTPException(404)
    data=(BASE/id/(case+".bin")).read_bytes()
    if digest(data)!=r["sha256"]: raise HTTPException(409,"Image checksum changed")
    im=decode(data,max_bytes=128*1024*1024)
    im.thumbnail((900,900))
    buf=io.BytesIO()
    im.save(buf,format="PNG")
    from fastapi.responses import Response
    return Response(buf.getvalue(),media_type="image/png")

@app.get("/api/runs/{id}/input/{case}")
def model_input(id: str, case: str):
    job=load(id)
    r=next((r for r in job["cases"] if r["case_id"]==case and "sha256" in r),None)
    if not r: raise HTTPException(404)
    data=(BASE/id/(case+".bin")).read_bytes()
    if digest(data)!=r["sha256"]: raise HTTPException(409,"Image checksum changed")
    im=decode(data,max_bytes=128*1024*1024).resize((384,384),Image.Resampling.BILINEAR)
    buf=io.BytesIO()
    im.save(buf,format="PNG")
    return Response(buf.getvalue(),media_type="image/png")

@app.get("/api/history")
def history():
    if not BASE.exists(): return []
    result=[]
    for p in BASE.glob("*/run.json"):
        try:
            j=json.loads(p.read_text(encoding="utf-8"))
            result.append({k:j.get(k) for k in ("id","created","status","role","metrics")})
        except (ValueError,OSError): pass
    return sorted(result,key=lambda r:r["created"],reverse=True)

@app.delete("/api/runs/{id}")
def delete_run(id: str, confirm: str = ""):
    job=load(id)
    if confirm!=id: raise HTTPException(400,"Confirm the run ID to delete its local copies")
    if job["status"]=="running": raise HTTPException(409,"Cancel the running job first")
    folder=BASE/id
    if folder.is_symlink() or folder.resolve().parent!=BASE.resolve():
        raise HTTPException(400,"Invalid run directory")
    entries=list(folder.iterdir())
    if any(p.is_symlink() or not p.is_file() or not (p.name in ("run.json","run.tmp") or re.fullmatch(r"case_\d{4}\.bin",p.name)) for p in entries):
        raise HTTPException(409,"Unexpected files in run directory; review manually")
    for p in entries: p.unlink()
    folder.rmdir()
    jobs.pop(id,None)
    return {"deleted":True}

@app.get("/api/runs/{id}/export")
def export(id: str, format: str = "json"):
    job=load(id)
    if format in ("manifest","metrics"):
        payload=job.get("metrics") if format=="metrics" else {
            **{k:job.get(k) for k in ("id","created","role","status","model","model_sha256","preprocess","threshold","config_version","dataset_sha256","preflight","label_matching")},
            "cases":[{k:r.get(k) for k in ("case_id","original_sha256","sha256","grade","source","group","status","label_match")}
                     for r in job["cases"]]}
        return JSONResponse(payload,headers={"Content-Disposition":f'attachment; filename="quasarix-{id}-{format}.json"'})
    if format=="csv":
        out=io.StringIO(newline="")
        writer=csv.DictWriter(out,fieldnames=["case_id","source","grade","label_match","status","score","prediction","latency_ms","reason",
                              "model","model_sha256","threshold","config_version","dataset_sha256"],extrasaction="ignore")
        writer.writeheader()
        for r in job["cases"]:
            safe={**r,**{k:job.get(k) for k in ("model","model_sha256","threshold","config_version","dataset_sha256")}}
            for key in ("source","reason"):
                if isinstance(safe.get(key),str) and safe[key].lstrip().startswith(("=","+","-","@")):
                    safe[key]="'"+safe[key]
            writer.writerow(safe)
        return Response(out.getvalue(),media_type="text/csv",headers={"Content-Disposition":f'attachment; filename="quasarix-{id}.csv"'})
    if format=="html":
        m=job.get("metrics",{})
        def percent(v): return "N/A" if v is None else f"{100*v:.2f}%"
        cells="".join(f"<tr><th>{html.escape(k.replace('_',' '))}</th><td>{(str(round(m[k],4)) if k=='roc_auc' and m.get(k) is not None else percent(m.get(k)))}</td></tr>"
                      for k in ("accuracy","sensitivity","specificity","balanced_accuracy","precision","npv","f1","roc_auc","average_precision","coverage"))
        grade_rows="".join(f"<tr><td>{g}</td><td>{v['n']}</td><td>{v['errors']}</td><td>{percent((v['n']-v['errors'])/v['n'] if v['n'] else None)}</td></tr>" for g,v in m.get("by_grade",{}).items())
        source_rows="".join(f"<tr><td>{html.escape(s)}</td><td>{v['n']}</td><td>{v['errors']}</td></tr>" for s,v in m.get("by_source",{}).items())
        (tn,fp),(fn,tp)=m.get("confusion",[[0,0],[0,0]])
        case_rows="".join(
            f"<tr><td>{html.escape(r['case_id'])}</td><td>{html.escape(str(r.get('grade','')))}</td><td>{html.escape(r.get('label_match',''))}</td>"
            f"<td>{html.escape(str(r.get('prediction','')))}</td><td>{r['score']:.4f}</td></tr>"
            for r in job["cases"] if r.get("status")=="scored" and r.get("score") is not None)
        reliability_rows="".join(
            f"<tr><td>{v['mean_score']:.4f}</td><td>{v['positive_fraction']:.4f}</td><td>{v['n']}</td></tr>"
            for v in m.get("reliability",[]))
        roc=m.get("roc",[])
        if roc:
            stride=max(1,len(roc)//250)
            points=" ".join(f"{40+260*x:.2f},{164-140*y:.2f}" for x,y in roc[::stride]+[roc[-1]])
            roc_svg=(f'<svg viewBox="0 0 340 210" width="340" role="img" aria-label="ROC curve; x-axis false positive rate from 0 to 1; y-axis true positive rate from 0 to 1">'
                     f'<path d="M40 24 V164 H300" fill="none" stroke="#82786d"/>'
                     f'<path d="M40 164 L300 24" stroke="#b9aa98" stroke-dasharray="4 4"/>'
                     f'<polyline points="{points}" fill="none" stroke="#a34c35" stroke-width="2"/>'
                     '<g fill="#5d564e" font-size="10" text-anchor="middle"><path d="M40 164v5 M170 164v5 M300 164v5" stroke="#82786d"/>'
                     '<text x="40" y="182">0.0</text><text x="170" y="182">0.5</text><text x="300" y="182">1.0</text>'
                     '<text x="170" y="204" font-size="11">X: false positive rate (FPR)</text></g>'
                     '<g fill="#5d564e" font-size="10" text-anchor="end"><path d="M35 164h5 M35 94h5 M35 24h5" stroke="#82786d"/>'
                     '<text x="31" y="168">0.0</text><text x="31" y="98">0.5</text><text x="31" y="28">1.0</text>'
                     '<text transform="translate(12 94) rotate(-90)" text-anchor="middle" font-size="11">Y: true positive rate (TPR)</text></g></svg>')
        else: roc_svg="<p>ROC unavailable for this cohort.</p>"
        body=f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Quasarix report</title>
        <style>body{{font:15px system-ui;max-width:820px;margin:40px auto;color:#302c27}}h1,h2{{font-family:Georgia,serif;font-weight:normal}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;text-align:left;padding:8px}}code{{overflow-wrap:anywhere}}@media print{{body{{margin:0}}table{{break-inside:avoid}}}}</style>
        <h1>Quasarix evaluation</h1><p>Research only. Run {id} · {html.escape(job['status'])}</p>
        <p>Role {html.escape(job['role'])} · Model {MODEL_VERSION} · <code>{MODEL_HASH}</code></p><p>Threshold {THRESHOLD} · {html.escape(job['preprocess'])}</p>
        <p>Configuration {html.escape(job.get('config_version','unknown'))} · Dataset <code>{html.escape(job.get('dataset_sha256','unknown'))}</code></p>
        <p>Scored labeled images: {m.get('labeled_scored',0)} / {m.get('total',0)} total. Unknown labels are excluded from metrics.</p>
        <table>{cells}</table><h2>Confusion matrix</h2><table><tr><th>Reference / prediction</th><th>Grades 0–1</th><th>Grades 2–4</th></tr><tr><th>Grades 0–1</th><td>{tn}</td><td>{fp}</td></tr><tr><th>Grades 2–4</th><td>{fn}</td><td>{tp}</td></tr></table>
        <h2>Agreement by reference grade</h2><table><tr><th>Grade</th><th>Count</th><th>Errors</th><th>Correct</th></tr>{grade_rows}</table>
        <h2>Source breakdown</h2><table><tr><th>Source</th><th>Count</th><th>Errors</th></tr>{source_rows}</table>
        <h2>ROC curve</h2>{roc_svg}
        <h2>Score reliability</h2><p>Raw scores are uncalibrated. Brier score {m.get('brier') if m.get('brier') is not None else 'N/A'}.</p>
        <table><tr><th>Mean score</th><th>Observed positive rate</th><th>Count</th></tr>{reliability_rows}</table>
        <h2>Scored cases</h2><p>Prediction 0 means grades 0–1. Prediction 1 means grades 2–4.</p>
        <table><tr><th>Case</th><th>Reference grade</th><th>Label match</th><th>Prediction</th><th>Score</th></tr>{case_rows}</table>
        <p>{html.escape(m.get('interval_unit','Intervals unavailable'))}. Scores are uncalibrated. Dataset independence is unverified.</p></html>"""
        return HTMLResponse(body,headers={"Content-Disposition":f'attachment; filename="quasarix-{id}.html"'})
    if format!="json": raise HTTPException(400,"Unsupported export format")
    return JSONResponse(job,headers={"Content-Disposition":f'attachment; filename="quasarix-{id}.json"'})

dist=ROOT/"workstation"/"dist"
if dist.is_dir():
    app.mount("/",StaticFiles(directory=dist,html=True),name="ui")


