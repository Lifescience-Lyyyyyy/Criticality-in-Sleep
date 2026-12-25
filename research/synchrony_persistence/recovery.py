"""One post-hoc comparison on a common 40–160 ms calibration range."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from prepare import write

STATES=("Wake","NREM","REM")
SLOW=np.exp(-np.arange(1,11)/30)
FAST=np.exp(-np.arange(1,11))


def feedback(par):
    w,h,b=par
    a=h*(1-b)
    u=[1.,h]
    for _ in range(9):
        u.append(a*u[-1]+b*u[-2])
    return w*SLOW+(1-w)*np.array(u[1:])


def estimate(target,model):
    a=target[0]
    if model=="baseline4":
        d=a*(SLOW-FAST)[:4]
        w=np.clip(np.dot(target[1:]-a*FAST[:4],d)/np.dot(d,d),0,1)
        return a*(w*SLOW+(1-w)*FAST),[w,None,None]
    def error(par):
        return a*feedback(par)[:4]-target[1:]
    starts=[(.1,.6,-.5),(.5,.1,-.5),(.75,.3,.1),(.3,.7,.3)]
    opt=min((least_squares(error,x,bounds=([0,-.97,-.97],[1,.97,.97])) for x in starts),
            key=lambda result:result.cost)
    assert opt.success and max(abs(np.roots([1,-opt.x[1]*(1-opt.x[2]),-opt.x[2]])))<1
    return a*feedback(opt.x),opt.x.tolist()


def main():
    old=Path("off.json").read_bytes()
    assert sha256(old).hexdigest()=="8e86a37ec70c17493ed453139e9b26914f32ae3e51d844cd4317266921edfa13"
    rho={r["id"]:np.array(r["gamma"])*r["bins"]/(r["bins"]-1) for r in json.loads(old)}
    source=Path("transfer.json").read_bytes()
    assert sha256(source).hexdigest()=="ad409848f724bc59ac22f604a0b1ebaeb2f4038ebe5c44d8a64ac26c6126f370"
    features=defaultdict(dict)
    for r in json.loads(source):
        if r["mode"]=="joint":
            features[r["region"],r["magnitude"]][r["subject"]]=np.r_[1-1/r["fano"],rho[r["original"]][:4]]
    rows=[]
    regions=("V1","PoSub","CA1")
    for g,t in product(regions,STATES):
        data=features[g,t]
        for sub in sorted(data)+["other"]:
            if sub=="other":
                train=[np.mean(list(features[k,t].values()),0) for k in regions if k!=g]
            else:
                train=[v for i,v in data.items() if i!=sub]
            target=np.mean(train,axis=0)
            for model in ("baseline4","feedback"):
                gamma,par=estimate(target,model)
                mode="external" if sub=="other" else "loo"
                rows.append(dict(id="_".join([mode,model,g,sub,t]),mode=mode,model=model,
                                 region=g,subject=sub,magnitude=t,kernel=t,amplitude=target[0],
                                 parameter=par[0],h=par[1],b=par[2],gamma=gamma.tolist(),
                                 order=5,alternate_order=10,width_ms=40,bins=0,
                                 residual_5=None,residual_10=None))
    assert len(rows)==198
    write(rows,"recovery.json")


if __name__=="__main__":
    main()
