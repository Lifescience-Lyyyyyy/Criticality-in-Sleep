"""Post hoc: predict held-out rates with past counts only, then add a separate readout."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from fetch import AREAS, STATES

# Ten seconds of past data. The most recent 400 ms is also available separately.
def design(z,h,rng):
    n = len(z)
    x = z.reshape(n,500,8,-1).sum(2).astype(float)
    idx = np.array([rng.permutation(x.shape[-1])[:2*h] for _ in range(12)]).reshape(-1,h)
    a = np.array([x[:,:,i].mean(axis=2) for i in idx])
    # Only other blocks of this recording estimate tonic rate; current block is never used.
    mean = a.mean(axis=2,keepdims=True)
    a -= (mean.sum(axis=1,keepdims=True)-mean)/(n-1)
    b = a.reshape(len(a),n,10,50).mean(-1)
    y = b[:,:,5:]
    same = y.reshape(12,2,n,5)[:,::-1].reshape(y.shape)
    recent = a.reshape(len(a),n,10,50)[:,:,4:9,-10:].mean(-1)
    past = np.stack([b[:,:,5-i:10-i] for i in range(1,6)],axis=-1)
    assert np.array_equal(past[:,:,-1,0],b[:,:,8])
    # Use only the previous five bins to locate a shift, then extrapolate the latest level.
    u = (np.arange(5)[None,:]<np.arange(1,5)[:,None]).astype(float)
    u -= u.mean(1,keepdims=True)
    u /= np.linalg.norm(u,axis=1,keepdims=True)
    proj = past@u.T
    k = np.argmax(abs(proj),axis=-1)
    level = past.mean(-1)+u[k,0]*np.take_along_axis(proj,k[...,None],axis=-1)[...,0]
    d = np.stack([y,recent,*np.moveaxis(past,-1,0),same,level],axis=-1).reshape(-1,9)
    c = d.T@d
    return c/c[0,0]


def score(train,test,cols):
    w = np.linalg.solve(train[np.ix_(cols,cols)],train[cols,0])
    return 2*w@test[cols,0]-w@test[np.ix_(cols,cols)]@w


def run():
    rng = np.random.default_rng(12610)
    rows = []
    sessions = json.load(open("sessions.json"))
    models = dict(recent=[1,2],history=[1,2,3,4,5,6],shared=[1,2,7],both=[1,2,3,4,5,6,7],
                  step_past=[1,2,3,4,5,6,8],all=list(range(1,9)))
    for state in STATES:
        for area in AREAS:
            data = {}
            for r in sessions:
                day,animal,h = r["day"],r["animal"],r["m"]//2
                with np.load(day+"_"+animal+".npz") as z:
                    data[day,animal] = design(z[area+"_"+state],h,rng)
            for (day,animal),test in data.items():
                others = [c for (d,a),c in data.items() if d=="first" and a!=animal]
                assert len(others)==6
                train = np.mean(others,axis=0)
                q = {k:score(train,test,cols) for k,cols in models.items()}
                rows.append(dict(day=day,animal=animal,state=state,area=area,**q,
                         older=q["history"]-q["recent"],older_cond=q["both"]-q["shared"],
                         common=q["both"]-q["history"],adaptive=q["step_past"]-q["history"],
                         adaptive_cond=q["all"]-q["both"]))
    out = pd.DataFrame(rows)
    print((out.groupby(["day","state","area"]).mean(numeric_only=True)*100).round(3).to_string())
    print((out.set_index(["day","state","area"])[["older","older_cond","common","adaptive","adaptive_cond"]]>0).groupby(level=[0,1,2]).sum())
    out.to_csv("history.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    run()
