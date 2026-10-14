"""Remote DeepXDE benchmark; run from repository root."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from deepxde_comparison import train
from fourier_reference import exact_solution

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--iterations",type=int,default=15000)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,0,1,2,3])
    p.add_argument("--output",default="results/deepxde_remote.json")
    a=p.parse_args()
    if os.environ.get("DDE_BACKEND")!="pytorch":
        raise RuntimeError("Set DDE_BACKEND=pytorch")
    x,t=np.meshgrid(np.linspace(0,1,151),np.linspace(0,.5,101))
    points=np.stack([x.ravel(),t.ravel()],axis=1)
    truth=exact_solution(points[:,0],points[:,1])
    results=[]
    for seed in a.seeds:
        start=time.perf_counter()
        model=train(seed=seed,iterations=a.iterations)
        pred=model.predict(points).reshape(-1)
        results.append({"seed":seed,"relative_l2":float(np.linalg.norm(pred-truth)/np.linalg.norm(truth)),
                        "wall_seconds":time.perf_counter()-start,"iterations":a.iterations})
        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(results,indent=2)+"\n")
    print(out)

if __name__=="__main__":
    main()
