from __future__ import annotations
import hashlib
import io
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "mobile/app/src/main/assets"
MODEL_HASH = "123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7"
MODEL_VERSION = "D6-B1"
THRESHOLD = 0.5

def digest(data):
    return hashlib.sha256(data).hexdigest()

def decode(data, max_bytes=10 * 1024 * 1024):
    if len(data) > max_bytes:
        raise ValueError("Image exceeds 10 MiB")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ("JPEG", "PNG"):
                raise ValueError("Only JPEG and PNG are supported")
            if not (32 <= im.width <= 8000 and 32 <= im.height <= 8000) or im.width * im.height > 40_000_000:
                raise ValueError("Unsupported image dimensions")
            im.load()
            rgb = im.convert("RGB")
            if np.asarray(rgb).std() < 1:
                raise ValueError("Image is blank or nearly uniform")
            return rgb
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Unreadable image") from exc

def tensor(im):
    a = np.asarray(im.resize((384,384), Image.Resampling.BILINEAR), dtype=np.float32)
    return np.ascontiguousarray((a / np.float32(127.5) - np.float32(1)).transpose(2,0,1)[None])

class Engine:
    def __init__(self):
        import onnxruntime as ort
        path = ASSETS / "d6.onnx"
        if digest(path.read_bytes()) != MODEL_HASH:
            raise ValueError("D6 ONNX checksum mismatch")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    def predict(self, im):
        start = time.perf_counter()
        score = float(self.session.run(None, {"image": tensor(im)})[0].reshape(-1)[0])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid model output")
        return {"score": score, "prediction": int(score >= THRESHOLD),
                "latency_ms": (time.perf_counter()-start)*1000}

def metrics(rows):
    scored = [r for r in rows if r.get("status") == "scored" and r.get("grade") is not None]
    n = len(scored)
    cm = [[0,0],[0,0]]
    grades = {str(g): {"n":0,"errors":0} for g in range(5)}
    sources = {}
    for r in scored:
        y = int(r["grade"] >= 2)
        p = r["prediction"]
        cm[y][p] += 1
        g = grades[str(r["grade"])]
        g["n"] += 1
        g["errors"] += int(y != p)
        s = sources.setdefault(r.get("source") or "unspecified", {"n":0,"errors":0})
        s["n"] += 1
        s["errors"] += int(y != p)
    (tn,fp),(fn,tp) = cm
    def ratio(a,b): return a/b if b else None
    sens, spec = ratio(tp,tp+fn), ratio(tn,tn+fp)
    result = {"total":len(rows), "scored":sum(r.get("status")=="scored" for r in rows),
              "labeled_scored":n, "confusion":cm, "by_grade":grades, "by_source":sources,
              "accuracy":ratio(tp+tn,n), "sensitivity":sens, "specificity":spec,
              "balanced_accuracy":(sens+spec)/2 if sens is not None and spec is not None else None,
              "precision":ratio(tp,tp+fp), "npv":ratio(tn,tn+fn),
              "f1":ratio(2*tp,2*tp+fp+fn), "majority_baseline":ratio(max(tp+fn,tn+fp),n),
              "coverage":ratio(sum(r.get("status")=="scored" for r in rows),len(rows)),
              "roc_auc":None,"average_precision":None,"roc":[]}
    if tp+fn and tn+fp:
        y = [int(r["grade"]>=2) for r in scored]
        s = [r["score"] for r in scored]
        result["roc_auc"] = float(roc_auc_score(y,s))
        result["average_precision"] = float(average_precision_score(y,s))
        fpr,tpr,_ = roc_curve(y,s)
        result["roc"] = [[float(x),float(y)] for x,y in zip(fpr,tpr)]
    result["intervals"] = None
    result["interval_unit"] = "unavailable"
    labeled_total=sum(r.get("grade") is not None for r in rows)
    result["labeled_total"]=labeled_total
    result["all_labeled_accuracy"]=ratio(tp+tn,labeled_total)
    result["source_grade"]={}
    for r in scored:
        key=r.get("source") or "unspecified"
        per=result["source_grade"].setdefault(key,{})
        cell=per.setdefault(str(r["grade"]),{"n":0,"errors":0})
        cell["n"]+=1
        cell["errors"]+=int(int(r["grade"]>=2)!=r["prediction"])
    result["score_histogram"]=[0]*10
    result["reliability"]=[]
    result["brier"]=None
    result["pr"]=[]
    if n:
        scores=np.array([r["score"] for r in scored])
        truth=np.array([int(r["grade"]>=2) for r in scored])
        bins=np.minimum((scores*10).astype(int),9)
        result["score_histogram"]=np.bincount(bins,minlength=10).tolist()
        result["brier"]=float(np.mean((scores-truth)**2))
        for b in range(10):
            mask=bins==b
            if mask.any():
                result["reliability"].append({"n":int(mask.sum()),"mean_score":float(scores[mask].mean()),
                                               "positive_fraction":float(truth[mask].mean())})
        if tp+fn and tn+fp:
            precision_curve,recall_curve,_=precision_recall_curve(truth,scores)
            result["pr"]=[[float(x),float(y)] for x,y in zip(recall_curve,precision_curve)]
    if n:
        # Resample whole known groups only when every scored label has a group.
        groups = [r.get("group") for r in scored]
        if all(groups) and len(set(groups)) >= 2:
            keys = sorted(set(groups))
            by_group = {k:np.zeros(4,dtype=np.int64) for k in keys}
            for r in scored:
                by_group[r["group"]][2*int(r["grade"]>=2)+r["prediction"]] += 1
            counts = np.stack([by_group[k] for k in keys])
            rng = np.random.default_rng(42)
            samples = []
            for _ in range(500):
                tn1,fp1,fn1,tp1 = counts[rng.integers(0,len(keys),len(keys))].sum(axis=0)
                samples.append([ratio(tn1+tp1,tn1+fp1+fn1+tp1),
                    ratio(tp1,tp1+fn1),ratio(tn1,tn1+fp1)])
            result["intervals"] = {}
            for i,key in enumerate(("accuracy","sensitivity","specificity")):
                vals=[float(x[i]) for x in samples if x[i] is not None]
                result["intervals"][key]=[float(v) for v in np.quantile(vals,[.025,.975])] if vals else None
            result["interval_unit"] = "known group bootstrap, 500 draws, seed 42"
        else:
            result["interval_unit"] = "No interval calculated; patient grouping incomplete"
    return result

