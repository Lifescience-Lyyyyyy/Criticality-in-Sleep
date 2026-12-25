"""Freeze folds at 20 s, then project predictions and match them to observations."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from fetch import AREAS,STATES
from triad import train,read,curves
from model import moments,projection,T
from dynamics import covariance,fit,switch


def freeze(rows):
    data,_=train(rows)
    mice=sorted({r["animal"] for r in rows})
    fitted,log={},[]
    for test in mice+["external"]:
        training=[m for m in mice if m!=test]
        for a in AREAS:
            for state in STATES:
                target=np.mean([data[m,a,state] for m in training],axis=0)
                p,err=fit(target)
                fitted[test,a,state]=p
                log.append(dict(test=test,training="|".join(training),area=a,state=state,**p,**err))
    pars=pd.DataFrame(log)
    pars.to_csv("coefficients.csv",index=False)
    print(pars[pars.test=="external"].drop(columns=["test","training"]).round(5).to_string(index=False))
    return fitted


def main():
    paired=json.load(open("sessions.json"))
    fitted=freeze(paired)
    # Compare with the fixed predictions and sufficient statistics from the previous round.
    old=pd.read_csv("params.csv")
    old=old[old.model=="full"].set_index(["test","area","state"])
    before=pd.read_csv("design.csv",dtype={"day":str})
    prev={r["id"]:r for r in json.load(open("triad.json"))}
    keys=["asset","area","state","seconds","model"]
    ids=before.set_index(keys).id
    extra=json.load(open("extra.json"))
    ext=[dict(day=r.day,asset=r.asset,animal=r.animal,m=r.m,blocks=prev[r.id]["bins"]//T,area=r.area)
         for r in before[~before.day.isin(["first","repeat"])].drop_duplicates("asset").itertuples()]
    assert len(ext)==49 and len(set(r["asset"] for r in paired+extra+ext))==70
    entries,index,cache,checks=[],[],{},[]
    for r in paired+extra+ext:
        day,m,n,uid=r["day"],r["m"],r["blocks"],r["asset"]
        test="external" if "area" in r else r["animal"]
        for state in STATES:
            if day=="extra":
                with np.load(uid+".npz") as f:
                    x={a:f[a+"_"+state] for a in AREAS}
                    assert all(sha256(v.tobytes()).hexdigest()==r["arrays"][a+"_"+state] for a,v in x.items())
            elif test!="external":
                x=read(r,state)
            for a in ([r["area"]] if test=="external" else AREAS):
                base=old.loc[test,a,state]
                for sec in ((20,5,2) if day in ("first","extra") else (20,2)):
                    w=sec*25
                    row=dict(day=day,animal=r["animal"],asset=uid,area=a,state=state,seconds=sec,m=m,n=n)
                    A,C,_=moments(base.memory,base.coupling,base.global_var,w)
                    predictions={"old":A/m+C,"new":projection(w)@covariance(fitted[test,a,state],m)}
                    if test!="external":
                        d,c,_=curves(x[a],w)
                        predictions["obs"]=d/m+c
                    if sec!=5 and day!="extra":
                        for k,kind in [("obs","obs"),("old","full")]:
                            code=ids[uid,a,state,sec,kind]
                            if k in predictions:
                                checks.append(max(abs(gamma(predictions.pop(k),n)-prev[code]["gamma"])))
                            index.append(dict(**row,kind=k,id=code,source="triad"))
                    for k,c in predictions.items():
                        code=emit(entries,cache,c,n)
                        index.append(dict(**row,kind=k,id=code,source="modes"))
    assert len(checks)==420 and max(checks)<1e-9
    print("prior observation and prediction checks",len(checks),"max error",max(checks))
    # Fixed m and exposure for the four-factor contrasts. No per-mouse inference from masks.
    for a in AREAS:
        pair=[fitted["external",a,s] for s in STATES]
        for mask in range(16):
            p=switch(*pair,mask)
            variants={"mix":p}
            if mask in (0,15):
                variants.update(aperiodic=dict(p,hz=0.),private_flat=dict(p,unit_osc=0.,white=p["white"]+p["unit_osc"]),
                                local_flat=dict(p,local_osc=0.,instant=p["instant"]+p["local_osc"]))
            for kind,z in variants.items():
                for sec in (20,5,2):
                    code=emit(entries,cache,projection(sec*25)@covariance(z,20),30)
                    index.append(dict(day="factor",area=a,state=str(mask),seconds=sec,kind=kind,
                                      animal="pooled",asset="fixed",m=20,n=30,id=code,source="modes"))
    # Refit original observed anchors on the same runner.
    for r in before.query("day=='first' and model=='obs' and animal=='YutaMouse39'").itertuples():
        entries.append(dict(prev[r.id],id="audit_"+r.id))
    assert len({r["id"] for r in entries})==len(entries)
    Path("modes.json").write_text(json.dumps(entries,separators=(",",":"))+"\n")
    pd.DataFrame(index).to_csv("index.csv",index=False)
    print("design",len(index),"unique new fits including anchors",len(entries))


def gamma(c,n):
    return (1-1/(T*n))*c[1:11]/c[0]


def emit(entries,cache,c,n):
    g=gamma(c,n)
    key=n,g.tobytes()
    if key not in cache:
        assert c[0]>0 and np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
        code="f"+str(len(entries))
        cache[key]=code
        entries.append(dict(id=code,bins=T*n,width_ms=40,gamma=g.tolist(),order=5,alternate_order=10,
                            residual_5=None,residual_10=None))
    return cache[key]


if __name__=="__main__":
    main()
