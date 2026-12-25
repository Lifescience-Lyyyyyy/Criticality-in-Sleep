"""Colab CPU. Predict held-out units using disjoint calibration sets."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.linalg import toeplitz

REGIONS = ("V1","PoSub","CA1")
STATES = ("NREM","REM")


def panel(root):
    def checked(path, digest):
        raw = (root/path).read_bytes()
        assert sha256(raw).hexdigest()==digest
        return json.loads(raw)
    meta = checked("components.json","984da4562d70f342e180c1fbf4d1c397e1d0fc4bf8afe710474e3b050fa580e4")
    series = checked("off.json","8e86a37ec70c17493ed453139e9b26914f32ae3e51d844cd4317266921edfa13")
    keys = {(r["region"],r["subject"],r["state"]):r["id"] for r in meta if r["state"] in STATES}
    obs = {r["id"]:np.array(r["gamma"])*r["bins"]/(r["bins"]-1) for r in series}
    ids = {g:sorted(s for h,s,t in keys if g==h and t=="NREM") for g in REGIONS}
    assert len(keys)==60 and [len(ids[g]) for g in REGIONS]==[13,11,6]
    data = {g:np.array([[obs[keys[g,s,t]] for t in STATES] for s in ids[g]]) for g in REGIONS}
    return ids, data, keys


def forecasts(source, nrem):
    delta = .5*(nrem.mean(0)-source[0])
    return source+delta


def designs(ids, data):
    for g in REGIONS:
        source = np.mean([data[h].mean(0) for h in REGIONS if h!=g],0)
        for j,t in enumerate(STATES):
            yield g,(),t,"base",source[j]
        for k in (1,2):
            for idx in combinations(range(len(ids[g])),k):
                idx = list(idx)
                cal = tuple(ids[g][i] for i in idx)
                main = forecasts(source, data[g][idx,0])
                for j,t in enumerate(STATES):
                    yield g,cal,t,"nrem",main[j]
                # Information control only. This branch knows the calibrators' REM.
                yield g,cal,"REM","rem",.5*(data[g][idx,1].mean(0)+source[1])


def run():
    ids,data,_ = panel(Path("."))
    rows = []
    for g,cal,t,model,pred in designs(ids,data):
        eig = np.linalg.eigvalsh(toeplitz(np.r_[1.,pred]))[0]
        uid = "_".join((model,g,t,*cal))
        assert eig>0,(uid,eig)
        rows.append(dict(id=uid,region=g,cal=list(cal),state=t,model=model,
                         min_eigenvalue=eig,gamma=pred.tolist(),bins=0,width_ms=40,
                         order=5,alternate_order=10,residual_5=None,residual_10=None))
    assert len(rows)==len({r["id"] for r in rows})==540
    print("Minimum eigenvalue",min(r["min_eigenvalue"] for r in rows))
    raw = (json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n").encode()
    Path("ncal.json").write_bytes(raw)
    print("ncal.json",len(rows),sha256(raw).hexdigest())


if __name__=="__main__":
    run()
