"""Verify only the four bundled permission-cleared illustrations."""
import json
import time
import argparse
from pathlib import Path
import numpy as np
from quasarix.engine import ASSETS, Engine, decode, digest, tensor, MODEL_HASH

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"docs/evidence/quasarix-parity-current.json")
    args=parser.parse_args()
    start=time.perf_counter()
    engine=Engine()
    cold=(time.perf_counter()-start)*1000
    items=json.loads((ASSETS/"cases/index.json").read_text(encoding="utf-8"))
    results=[]
    times=[]
    for item in items:
        data=(ASSETS/"cases"/item["file"]).read_bytes()
        assert digest(data)==item["sha256"]
        im=decode(data)
        tensor_sha=digest(tensor(im).astype("<f4").tobytes())
        assert tensor_sha==item["tensor_sha256"], item["id"]
        prediction=engine.predict(im)
        delta=abs(prediction["score"]-item["pytorch_score"])
        assert delta<0.0001, (item["id"],delta)
        results.append({"illustration":item["id"],"tensor_sha256":tensor_sha,
                        "absolute_score_difference_from_saved_pytorch":delta})
        for _ in range(5):
            times.append(engine.predict(im)["latency_ms"])
    report={"scope":"Four open illustrations; no locked test or clinical evaluation",
            "onnx_sha256":MODEL_HASH,"cold_load_ms":cold,"warm_runs":len(times),
            "median_ms":float(np.median(times)),"p95_ms":float(np.quantile(times,.95)),
            "cases":results,"status":"passed"}
    target=args.output
    target.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="cases"},indent=2))

if __name__=="__main__": main()
