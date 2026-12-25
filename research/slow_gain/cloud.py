"""Compute paired and single-region predictions without refitting any held-out data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from triad import curves
from dynamics import covariance,projection,T
from compare import read,AREAS,KINDS,check


def gamma(c,n):
    return c[1:11]/c[0]*(1-1/(T*n))


def main():
    check()
    pars=pd.read_csv("weights.csv").set_index(["test","state","area","model"])
    orig=pd.read_csv("index.csv",dtype={"day":str})
    orig=orig[orig.day!="factor"].replace({"kind":{"new":"equal"}})
    before={r["id"]:r for r in json.load(open("modes.json"))}
    audit={r["id"]:r for r in json.load(open("triad.json"))}
    index=orig.to_dict("records")
    entries,cache,errors=[],{},[]
    def add(row,k,c):
        n=row["n"]
        g=gamma(c,n)
        key=(n,g.tobytes())
        if key not in cache:
            assert c[0]>0 and np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
            code="s"+str(len(entries))
            cache[key]=code
            entries.append(dict(id=code,bins=n*T,width_ms=40,gamma=g.tolist(),order=5,
                                alternate_order=10,residual_5=None,residual_10=None))
        index.append(dict(row,kind=k,id=cache[key],source="gain"))
    def forecast(row):
        m,s,a=row["m"],row["state"],row["area"]
        test="external" if row["day"].isdigit() else row["animal"]
        for k in KINDS:
            p=pars.loc[test,s,a,k]
            c=projection(row["seconds"]*25)@covariance(p,m)
            if k=="equal" and row["day"]!="other":
                errors.append(max(abs(gamma(c,row["n"])-before[row["id"]]["gamma"])))
            else:
                add(row,k,c)
    for r in orig[orig.kind=="equal"].to_dict("records"):
        forecast(r)
    assert len(errors)==420 and max(errors)<1e-9
    print("Previous model replay",len(errors),max(errors))
    for r in json.load(open("reserved.json")):
        if r["day"]!="other" or r["blocks"]<12:
            continue
        for a,x in read(r).items():
            for sec in (20,5,2):
                row=dict(day="other",animal=r["animal"],asset=r["asset"],area=a,state="NREM",
                         seconds=sec,m=r["m"],n=r["blocks"])
                d,c,_=curves(x,sec*25)
                add(row,"obs",d/r["m"]+c)
                forecast(row)
    for r in orig.query("day=='first' and animal=='YutaMouse39' and kind=='obs' and seconds!=5").itertuples():
        entries.append(dict(audit[r.id],id="audit_"+r.id))
    assert len(entries)==len({r["id"] for r in entries})
    pd.DataFrame(index).to_csv("plan.csv",index=False)
    Path("gain.json").write_text(json.dumps(entries,separators=(",",":"))+"\n")
    print("Rows",len(index),"unique fit inputs",len(entries))


if __name__=="__main__":
    main()
