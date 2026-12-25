"""Summarize one paired effect per recording or animal, without pooling event counts."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

A=Path(__file__).resolve().parent
R=A/"results"
D=A.parent/"criticality_dynamics_atlas/results"
sys.path.insert(0,str(A.parent/"method_extension"))
from audit import verified, table


def read(name):
    return json.loads((R/(name+".json")).read_bytes())


def check(path):
    _,values=verified("off",path,R)
    native={r["id"]:r for r in json.loads((D/"native_d2.json").read_bytes())["rows"]}
    with (D/"atlas.csv").open() as f:
        extra={"two_"+"_".join(r[k] for k in ("dandiset","subject","region","session","context","state")):r
               for r in csv.DictReader(f) if r["layer"]=="unit_matched"}
    errors=[]
    for r in read("states"):
        if r["source"]=="V1":
            continue
        if r["cohort"]=="three":
            m=native[r["native_id"]]
            prior=[m["d2"],m["d2_alt"]]
        else:
            m=extra[r["id"]]
            prior=[m["d2"],m["d2_AR10"]]
        for p,v in zip((5,10),prior):
            errors.append(abs(values[r["id"],p]-float(v)))
    assert len(errors)==396 and max(errors)<1e-5
    rc=read("off_receipt")
    rc.update(replayed=len(errors),max_error=max(errors))
    (R/"off_receipt.json").write_text(json.dumps(rc,indent=2)+"\n")
    print("Replayed",len(errors),"distances, maximum error",max(errors))


def summarize():
    with (R/"off_fits.csv").open() as f:
        distances={(r["id"],int(r["order"])):float(r["d2"]) for r in csv.DictReader(f) if r["d2"]}
    groups=defaultdict(lambda:defaultdict(list))
    metrics=["delta","off_r","control_r","ratio","slope_delta","per_min","duration_ms","mean_pairs"]

    def add(group,state,key,subject,value):
        groups[(*group,state,key)][subject].append(value)

    for r in read("primary"):
        for k in metrics:
            if k in r:
                add(("primary","V1","V1"),r["variant"],k,r["session"],r[k])
    for r in read("delays"):
        add(("delay","V1","V1"),str(r["delay_ms"]),"delta",r["session"],r["delta"])
    for r in read("calibration"):
        if r["valid"]:
            add(("model","simulation",r["branch"]),r["variant"],"delta",r["rep"],r["delta"])

    shifts={r["id"]:np.mean(r["shifted"],axis=0) for r in read("alignment")} if (R/"alignment.json").exists() else {}
    states=defaultdict(dict)
    keys=("cohort","source","region","subject","session","context")
    for r in read("states"):
        for p in (5,10):
            if (r["id"],p) in distances:
                r["d"+str(p)]=distances[r["id"],p]
        if r["id"] in shifts:
            r["extra_per_min"]=r["per_min"]-shifts[r["id"]][0]
            r["extra_rho200"]=r["rho200"]-shifts[r["id"]][1]
        states[tuple(r[k] for k in keys)][r["state"]]=r
    for key,window in states.items():
        g=key[:3]
        for a in window:
            for k in metrics+["d5","d10","rho40","rho200","mean_count","fano","extra_per_min","extra_rho200"]:
                if k not in window[a]:
                    continue
                add(g,a,k,key[3],window[a][k])
                if a in ("REM","Wake") and k in window["NREM"]:
                    add(g,a+"-NREM",k,key[3],window[a][k]-window["NREM"][k])

    units,summary=[],[]
    for (panel,source,region,state,k),by_subject in sorted(groups.items()):
        meta=dict(panel=panel,source=source,region=region,condition=state,metric=k)
        a={s:np.mean(x) for s,x in by_subject.items()}
        units.extend(dict(**meta,subject=s,value=v) for s,v in a.items())
        x=np.array(list(a.values()))
        low,high=(np.quantile(np.random.default_rng(230).choice(x,(5000,len(x))).mean(1),[.025,.975])
                  if len(x)>1 else (None,None))
        summary.append(dict(**meta,n=len(x),mean=x.mean(),median=np.median(x),negative=sum(x<0),
                            positive=sum(x>0),low=low,high=high))
    table("summary.csv",summary,R)
    table("subjects.csv",units,R)


if __name__=="__main__":
    if len(sys.argv)>1:
        check(Path(sys.argv[1]))
    summarize()
