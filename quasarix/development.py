"""Read-only access to the pinned reused-development evidence, never the test split."""
import csv, json, os, re, html
from functools import lru_cache
from pathlib import Path
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from PIL import Image
import io
from .engine import ROOT, digest, decode

router=APIRouter(prefix="/api/development")
MANIFEST_PIN="e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2"
REPORT_PIN="969ab8a5a08cd95c633eb139d820cd5b732d1145ab644aba8520755e5c2ee05f"

@lru_cache(maxsize=1)
def index():
    base=Path(os.environ.get("LOCALAPPDATA",str(Path.home())))
    manifest=base/"RetinaBench/binary-v2-manifests/train_val.csv"
    prediction=base/"QuasarixRetina/evidence/d6-development-20261227/predictions.csv"
    report_path=ROOT/"docs/evidence/quasarix-development-20261227.json"
    try:
        if digest(report_path.read_bytes())!=REPORT_PIN:
            raise ValueError("Development report checksum mismatch")
        report=json.loads(report_path.read_text(encoding="utf-8"))
        if digest(manifest.read_bytes())!=MANIFEST_PIN or digest(prediction.read_bytes())!=report["prediction_file_sha256"]:
            raise ValueError("Checksum mismatch")
        if report["test_evaluated"] or report["manifest_sha256"]!=MANIFEST_PIN:
            raise ValueError("Unexpected evidence role")
        with manifest.open(encoding="utf-8-sig",newline="") as f:
            lineage={digest(r["relative_path"].encode()):r for r in csv.DictReader(f) if r["split"]=="val"}
        with prediction.open(encoding="utf-8",newline="") as f:
            records=[]
            for p in csv.DictReader(f):
                r=lineage[p["case_id"]]
                if not re.fullmatch(r"images/[a-f0-9]{64}\.jpg",r["relative_path"]):
                    raise ValueError("Unexpected image path")
                if int(p["grade"])!=int(r["grade"]) or p["source"]!=r["source_dataset"]:
                    raise ValueError("Prediction and reference mismatch")
                score=float(p["score"])
                if not 0<=score<=1 or int(p["prediction"])!=int(score>=report["threshold"]):
                    raise ValueError("Prediction threshold mismatch")
                records.append({"case_id":p["case_id"],"grade":int(p["grade"]),"source":p["source"],
                    "score":score,"prediction":int(p["prediction"]),"status":"scored",
                    "_path":base/"RetinaBench/d1-data/cache"/r["relative_path"],"_sha":r["sha256"]})
        if len(records)!=6616 or len(lineage)!=6616: raise ValueError("Unexpected count")
        return records
    except (OSError,KeyError,ValueError) as exc:
        raise HTTPException(503,"Pinned development case files are unavailable or failed verification") from exc

def filtered_cases(grade, source, kind, low, high):
    if grade is not None and grade not in range(5): raise HTTPException(400,"Invalid grade")
    if kind not in ("all","errors","fn","fp","cell00","cell01","cell10","cell11") or low>high:
        raise HTTPException(400,"Invalid filter")
    records=index()
    filtered=[]
    for r in records:
        y=int(r["grade"]>=2); p=r["prediction"]
        if grade is not None and r["grade"]!=grade or source and r["source"]!=source or not low<=r["score"]<=high: continue
        if kind=="errors" and y==p or kind=="fn" and not (y==1 and p==0) or kind=="fp" and not (y==0 and p==1): continue
        if kind.startswith("cell") and kind!="cell"+str(y)+str(p): continue
        filtered.append(r)
    return filtered

def public(r):
    return {k:v for k,v in r.items() if not k.startswith("_")}

@router.get("/cases")
def cases(grade: int | None=None, source: str="", kind: str="all", low: float=Query(0,ge=0,le=1),
          high: float=Query(1,ge=0,le=1), offset: int=Query(0,ge=0), limit: int=Query(24,ge=1,le=100)):
    filtered=filtered_cases(grade,source,kind,low,high)
    return {"total":len(filtered),"offset":offset,"cases":[public(r) for r in filtered[offset:offset+limit]],
            "sources":sorted({r["source"] for r in index()})}

@router.get("/cases/export")
def export_cases(grade: int | None=None, source: str="", kind: str="all", low: float=Query(0,ge=0,le=1),
                 high: float=Query(1,ge=0,le=1)):
    rows=filtered_cases(grade,source,kind,low,high)
    out=io.StringIO(newline="")
    writer=csv.writer(out)
    writer.writerow(["case_id","reference_grade","source","score","prediction","model","threshold","manifest_sha256"])
    for r in rows:
        safe_source=r["source"]
        if safe_source.lstrip().startswith(("=","+","-","@")): safe_source="'"+safe_source
        writer.writerow([r["case_id"],r["grade"],safe_source,r["score"],r["prediction"],"D6-B1",0.5,MANIFEST_PIN])
    return Response(out.getvalue(),media_type="text/csv",headers={"Content-Disposition":'attachment; filename="quasarix-development-filtered.csv"'})

def score_analysis(rows):
    """Descriptive threshold sweep; never changes the frozen prediction."""
    scored=[r for r in rows if r.get("status")=="scored" and r.get("grade") in range(5) and r.get("score") is not None]
    import numpy as np
    grades=np.array([r["grade"] for r in scored],dtype=int)
    scores=np.array([r["score"] for r in scored],dtype=float)
    truth=grades>=2
    bins=np.minimum((scores*10).astype(int),9)
    histogram={str(c):np.bincount(bins[truth==c],minlength=10).tolist() for c in (0,1)}
    points=[]
    def rate(a,b): return float(a/b) if b else None
    for t in np.linspace(0,1,101):
        t=round(float(t),2)
        pred=scores>=t
        tn=int((~truth & ~pred).sum()); fp=int((~truth & pred).sum())
        fn=int((truth & ~pred).sum()); tp=int((truth & pred).sum())
        sens=rate(tp,tp+fn); spec=rate(tn,tn+fp)
        points.append({"threshold":round(float(t),2),"confusion":[[tn,fp],[fn,tp]],"sensitivity":sens,
          "specificity":spec,"accuracy":rate(tp+tn,len(scores)),"precision":rate(tp,tp+fp),
          "f1":rate(2*tp,2*tp+fp+fn),"grade2_recall":rate((pred & (grades==2)).sum(),(grades==2).sum()),
          "grade1_fpr":rate((pred & (grades==1)).sum(),(grades==1).sum())})
    return {"n":len(scored),"histogram":histogram,"thresholds":points}

@lru_cache(maxsize=1)
def development_analysis():
    return score_analysis(index())

@router.get("/analysis")
def analysis():
    return development_analysis()

@lru_cache(maxsize=1)
def dataset_summary():
    base=Path(os.environ.get("LOCALAPPDATA",str(Path.home())))/"RetinaBench/binary-v2-manifests"
    manifest=base/"train_val.csv"
    try:
        if digest(manifest.read_bytes())!=MANIFEST_PIN: raise ValueError("Manifest checksum mismatch")
        counts={}
        with manifest.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                split=r["split"]; grade=int(r["grade"])
                if split not in ("train","val") or grade not in range(5): raise ValueError("Unexpected manifest row")
                s=counts.setdefault(r["source_dataset"],{"train":[0]*5,"val":[0]*5,"missing_group":0})
                s[split][grade]+=1
                s["missing_group"]+=int(not r["group_id"])
        record=(base/"manifest_record.json").read_bytes()
        if digest(record)!="322163611d155d473b224d1a62ab070dcd3c355f9a18938d5217b1fbc0c82068":
            raise ValueError("Manifest record checksum mismatch")
        metadata=json.loads(record)
        if metadata["train_val_sha256"]!=MANIFEST_PIN or metadata["test_evaluated"]:
            raise ValueError("Unexpected manifest record")
        return {"manifest_sha256":MANIFEST_PIN,"sources":counts,"locked_test_rows":metadata["locked_test_rows"],
                "locked_count_source":"binary-v2 manifest_record.json; aggregate only",
                "scope":"Pinned train/validation manifest; no locked test rows read"}
    except (OSError,ValueError,KeyError) as exc:
        raise HTTPException(503,"Pinned dataset summary unavailable") from exc

@router.get("/datasets")
def datasets():
    return dataset_summary()

@router.get("/report")
def export_report(format: str="json"):
    path=ROOT/"docs/evidence/quasarix-development-20261227.json"
    raw=path.read_bytes()
    if digest(raw)!=REPORT_PIN: raise HTTPException(503,"Evidence checksum mismatch")
    report=json.loads(raw)
    if format=="json":
        return Response(raw,media_type="application/json",headers={"Content-Disposition":'attachment; filename="quasarix-development.json"'})
    if format!="html": raise HTTPException(400,"Unsupported report format")
    m=report["metrics"]
    def pct(v): return "N/A" if v is None else f"{100*v:.2f}%"
    rows="".join(f"<tr><td>{k}</td><td>{pct(m.get(k))}</td></tr>" for k in
                 ("accuracy","sensitivity","specificity","balanced_accuracy","precision","npv","f1"))
    grades="".join(f"<tr><td>{g}</td><td>{v['n']}</td><td>{v['errors']}</td></tr>" for g,v in m["by_grade"].items())
    sources="".join(f"<tr><td>{html.escape(s)}</td><td>{v['n']}</td><td>{v['errors']}</td></tr>"
                    for s,v in m["by_source"].items())
    reliability="".join(f"<tr><td>{v['mean_score']:.4f}</td><td>{v['positive_fraction']:.4f}</td><td>{v['n']}</td></tr>"
                        for v in m["reliability"])
    bins="".join(f"<tr><td>{i/10:.1f}–{(i+1)/10:.1f}</td><td>{n}</td></tr>" for i,n in enumerate(m["score_histogram"]))
    def curve(points,label,x_label,y_label):
        if not points: return "<p>Unavailable</p>"
        stride=max(1,len(points)//250)
        coords=" ".join(f"{40+260*x:.2f},{164-140*y:.2f}" for x,y in points[::stride]+[points[-1]])
        return (f'<svg viewBox="0 0 340 210" width="340" role="img" aria-label="{label} curve; x-axis {x_label} from 0 to 1; y-axis {y_label} from 0 to 1">'
                f'<path d="M40 24 V164 H300" fill="none" stroke="#82786d"/>'
                f'<polyline points="{coords}" fill="none" stroke="#a34c35" stroke-width="2"/>'
                '<g fill="#5d564e" font-size="10" text-anchor="middle"><path d="M40 164v5 M170 164v5 M300 164v5" stroke="#82786d"/>'
                '<text x="40" y="182">0.0</text><text x="170" y="182">0.5</text><text x="300" y="182">1.0</text>'
                f'<text x="170" y="204" font-size="11">X: {x_label}</text></g>'
                '<g fill="#5d564e" font-size="10" text-anchor="end"><path d="M35 164h5 M35 94h5 M35 24h5" stroke="#82786d"/>'
                '<text x="31" y="168">0.0</text><text x="31" y="98">0.5</text><text x="31" y="28">1.0</text>'
                f'<text transform="translate(12 94) rotate(-90)" text-anchor="middle" font-size="11">Y: {y_label}</text></g></svg>')
    (tn,fp),(fn,tp)=m["confusion"]
    body=f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Quasarix development evidence</title>
    <style>body{{font:15px system-ui;color:#302c27;max-width:850px;margin:40px auto}}h1,h2{{font-family:Georgia,serif}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}code{{overflow-wrap:anywhere}}</style>
    <h1>Quasarix · D6-B1 development evidence</h1><p>Reused validation · research only · threshold 0.50</p>
    <p>Manifest <code>{report['manifest_sha256']}</code></p><p>Model <code>{report['model_sha256']}</code></p>
    <table>{rows}</table><p>ROC-AUC {m['roc_auc']:.4f} · Average precision {m['average_precision']:.4f} · Brier {m['brier']:.4f}</p>
    <h2>Confusion matrix</h2><table><tr><th>Reference / prediction</th><th>0–1</th><th>2–4</th></tr>
    <tr><th>0–1</th><td>{tn}</td><td>{fp}</td></tr><tr><th>2–4</th><td>{fn}</td><td>{tp}</td></tr></table>
    <h2>Original grades</h2><table><tr><th>Grade</th><th>Images</th><th>Binary errors</th></tr>{grades}</table>
    <h2>Sources</h2><table><tr><th>Source</th><th>Images</th><th>Binary errors</th></tr>{sources}</table>
    <h2>ROC</h2><p>False positive rate / true positive rate</p>{curve(m["roc"],"ROC","false positive rate (FPR)","true positive rate (TPR)")}
    <h2>Precision–recall</h2><p>Recall / precision</p>{curve(m["pr"],"Precision recall","recall","precision")}
    <h2>Score reliability</h2><table><tr><th>Mean score</th><th>Observed positive rate</th><th>Images</th></tr>{reliability}</table>
    <h2>Score distribution</h2><table><tr><th>Raw score bin</th><th>Images</th></tr>{bins}</table>
    <p>Scores are uncalibrated. Unknown patient links and prior model selection limit interpretation. No locked test evaluation.</p></html>"""
    return Response(body,media_type="text/html",headers={"Content-Disposition":'attachment; filename="quasarix-development.html"'})

@router.get("/cases/{case}/image")
def image(case: str, view: str="original"):
    if view not in ("original","input"): raise HTTPException(400,"Invalid view")
    r=next((r for r in index() if r["case_id"]==case),None)
    if not r: raise HTTPException(404)
    try: data=r["_path"].read_bytes()
    except OSError as exc: raise HTTPException(404,"Development image missing") from exc
    if digest(data)!=r["_sha"]: raise HTTPException(409,"Development image checksum mismatch")
    im=decode(data)
    im=im.resize((384,384),Image.Resampling.BILINEAR) if view=="input" else im
    im.thumbnail((1200,1200))
    out=io.BytesIO()
    Image.frombytes("RGB",im.size,im.tobytes()).save(out,format="PNG")
    return Response(out.getvalue(),media_type="image/png",headers={"Cache-Control":"no-store"})

