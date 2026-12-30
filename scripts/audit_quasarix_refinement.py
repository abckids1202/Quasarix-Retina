"""Verify the pinned D6 architecture and benchmark only open illustrations."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from quasarix.engine import ROOT, ASSETS, Engine, decode, tensor, digest, MODEL_HASH

PIN="996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431"
sys.path.insert(0,str(ROOT/"scripts"))
from retina_binary import Model

def timing(fn, repetitions=8, sync=lambda:None):
    fn(); sync()
    times=[]
    for _ in range(repetitions):
        sync(); start=time.perf_counter(); fn(); sync()
        times.append((time.perf_counter()-start)*1000)
    return {"median_ms":float(np.median(times)),"p95_ms":float(np.quantile(times,.95)),"repetitions":repetitions}

def process_memory():
    if os.name=="nt":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD)]+[
                (name,ctypes.c_size_t) for name in ("PeakWorkingSetSize","WorkingSetSize",
                "QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage","QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage")]
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        fn=ctypes.WinDLL("psapi",use_last_error=True).GetProcessMemoryInfo
        fn.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        c=Counters();c.cb=ctypes.sizeof(c)
        if not fn(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb): return None
        return {"working_set_mib":c.WorkingSetSize/1024**2,"peak_working_set_mib":c.PeakWorkingSetSize/1024**2}
    return None

def main():
    ckpt=Path(os.environ["LOCALAPPDATA"])/"RetinaBench/binary-d6-b1-e6-h1-m4-a4-p3-seed42/best_auc.pt"
    if digest(ckpt.read_bytes())!=PIN: raise ValueError("D6 checkpoint checksum mismatch")
    torch.set_num_threads(2)
    state=torch.load(ckpt,map_location="cpu",weights_only=True)
    model=Model(1).eval()
    model.load_state_dict(state["model"],strict=True)
    items=json.loads((ASSETS/"cases/index.json").read_text(encoding="utf-8"))
    images=[]
    for item in items:
        data=(ASSETS/"cases"/item["file"]).read_bytes()
        if digest(data)!=item["sha256"]: raise ValueError("Illustration checksum mismatch")
        images.append(decode(data))
    x=torch.from_numpy(np.concatenate([tensor(im) for im in images],axis=0))
    engine=Engine()
    with torch.inference_mode():
        reference=model(x).sigmoid().flatten().numpy()
        singles=np.array([float(model(x[i:i+1]).sigmoid().item()) for i in range(len(x))])
        onnx=np.array([engine.predict(im)["score"] for im in images])
        sequential=np.array([engine.predict(im)["score"] for im in images])
        cpu=timing(lambda:model(x).sigmoid())
        ort=timing(lambda:[engine.predict(im) for im in images])
        gpu={"available":torch.cuda.is_available()}
        if gpu["available"]:
            gpu_model=Model(1).eval().cuda()
            gpu_model.load_state_dict(state["model"],strict=True)
            gx=x.cuda()
            torch.cuda.reset_peak_memory_stats()
            actual=gpu_model(gx).sigmoid().flatten().cpu().numpy()
            gpu.update(name=torch.cuda.get_device_name(0),max_score_delta=float(np.max(np.abs(actual-reference))),
                       timing_batch4=timing(lambda:gpu_model(gx).sigmoid(),sync=torch.cuda.synchronize),
                       peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
    delta=float(np.max(np.abs(reference-onnx)))
    if delta>1e-4 or np.max(np.abs(reference-singles))>1e-4 or np.max(np.abs(onnx-sequential))>1e-6:
        raise ValueError("D6 parity check failed")
    if gpu.get("max_score_delta",0)>1e-4: raise ValueError("GPU parity check failed")
    try:
        import psutil
        rss=psutil.Process().memory_info().rss/1024**2
    except ImportError:
        rss=None
    report={"scope":"Four permission-cleared illustrations only; no locked test",
        "checkpoint_sha256":PIN,"onnx_sha256":MODEL_HASH,"architecture":"EfficientNet-B0, one logit, sigmoid",
        "preprocess":"RGB, Pillow bilinear 384, scale 127.5 then embedded ImageNet normalization",
        "max_onnx_pytorch_delta":delta,"max_pytorch_batch_single_delta":float(np.max(np.abs(reference-singles))),
        "max_onnx_repeat_delta":float(np.max(np.abs(onnx-sequential))),
        "pytorch_cpu_batch4":cpu,"onnx_cpu_sequential4_including_preprocess":ort,
        "onnx_images_per_second":4000/ort["median_ms"],"gpu_pytorch":gpu,
        "process_rss_mib_end":rss,"process_memory":process_memory(),"status":"passed",
        "limitations":"GPU timing excludes input transfer; CPU ONNX includes preprocessing. Process peak includes both runtimes."}
    target=ROOT/"docs/evidence/quasarix-refinement-audit-20261227-v2.json"
    target.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()

