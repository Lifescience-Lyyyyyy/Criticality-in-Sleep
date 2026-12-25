"""Offline audit of cloud tables. No fitting or simulation."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

A=Path(__file__).resolve().parent
R=A/"results"
Q=A.parent/"three_model/results"
for name,h in json.loads((R/"inputs.json").read_bytes()).items():
    assert sha256((A.parents[1]/name).read_bytes()).hexdigest()==h
rc=json.loads((R/"modes_receipt.json").read_bytes())
assert rc["input_sha256"]==sha256((R/"modes.json").read_bytes()).hexdigest()
assert rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507" and "R2024b" in rc["matlab"]
f=pd.read_csv(R/"modes_fits.csv")
o=pd.read_csv(Q/"triad_fits.csv")
assert len(f)==rc["valid"]==rc["fits"] and f.valid.all()
ref=o.set_index(["id","order"]).d2
audit=f[f.id.str.startswith("audit_")]
assert len(audit)==16
for r in audit.itertuples():
    assert abs(ref[r.id[6:],r.order]-r.d2)<1e-5

idx=pd.read_csv(R/"index.csv",dtype={"day":str,"state":str})
animals=set(idx[idx.day=="first"].animal)
assert len(animals)==7 and animals==set(idx[idx.day=="extra"].animal)
assert idx.asset.nunique()==71 and len(set(idx.animal)-animals-{"pooled"})==17
assert len(idx)==1392 and len(set(idx[idx.day=="extra"].asset)&set(idx[idx.day!="extra"].asset))==0
pars=pd.read_csv(R/"coefficients.csv")
assert len(pars)==32 and pars.hz.between(5,10).all() and pars.tau.between(.02,3).all()
for r in pars.itertuples():
    assert set(r.training.split("|"))==animals-{r.test}
    assert min(r.instant,r.B,r.local_osc,r.unit_osc,r.global_var)>=0

cols=["day","animal","order","area","state","window"]
v=pd.read_csv(R/"forecast.csv",dtype={"day":str,"window":str}).set_index(cols).sort_index()
old=pd.read_csv(Q/"animals.csv",dtype={"day":str,"window":str}).replace({"state":{"state":"interaction"}}).set_index(cols)
assert np.allclose(v.loc[old.index,["obs","old","mean"]],old[["obs","full","mean"]])
data=pd.concat([o.assign(source="triad"),f.assign(source="modes")])
x=idx[idx.day!="factor"].merge(data,on=["source","id"])
t=x.assign(window=x.seconds.astype(str)).groupby(cols+["kind"]).d2.mean().unstack()
assert np.allclose(v.loc[t.index,t.columns],t)
for (day,animal,p,a,s,w),y in v.iterrows():
    if s=="interaction":
        assert np.allclose(y,v.loc[day,animal,p,a,"REM",w]-v.loc[day,animal,p,a,"NREM",w])
    if a=="gap":
        assert np.allclose(y,v.loc[day,animal,p,"DG",s,w]-v.loc[day,animal,p,"CA3",s,w])
    if w=="shift":
        assert np.allclose(y,v.loc[day,animal,p,a,s,"2"]-v.loc[day,animal,p,a,s,"20"])
        if day in ("first","extra"):
            assert np.allclose(y,v.loc[day,animal,p,a,s,"early"]+v.loc[day,animal,p,a,s,"late"])
masks=pd.read_csv(R/"masks.csv").set_index(["order","area","kind","state"]).sort_index()
summary=pd.read_csv(R/"mechanism.csv")
for r in summary.itertuples():
    z=masks.loc[(r.order,r.area,"mix"),r.window]
    # Independent subset weights for four-factor Shapley values.
    for j,name in enumerate(["strength","duration","rhythm","background"]):
        value=sum((z[k+(1<<j)]-z[k])/[4,12,12,4][k.bit_count()] for k in range(16) if not (k&(1<<j)))
        assert abs(value-getattr(r,name))<1e-9
    assert abs(z[15]-z[0]-r.I)<1e-9
print("Verified hashes, fit anchors, disjoint folds, endpoints, window splits and factor contributions.")

loss=pd.read_csv(R/"loss.csv")
assert np.allclose(loss.own+loss.pair,loss.total)
u=loss.set_index(["animal","day","area","state","source","span"])[["own","pair","total"]]
assert np.allclose(u.xs("20-2",level="span"),u.xs("20-5",level="span")+u.xs("5-2",level="span"))
z=u.xs(("20-5","NREM","obs"),level=["span","state","source"])
gap=z.xs("DG",level="area")-z.xs("CA3",level="area")
print("Paired mice with larger DG between-unit term", (gap.pair>0).groupby("day").sum().to_dict())
eff=pd.read_csv(R/"effects.csv",dtype={"day":str,"window":str}).set_index([c for c in cols if c!="animal"])
for k in ("new","old","mean"):
    group=v.groupby(level=[c for c in cols if c!="animal"])
    assert np.allclose(group[k].mean(),eff[k])
    mae=(v[k]-v.obs).abs().groupby(level=[c for c in cols if c!="animal"]).mean()
    assert np.allclose(mae,eff[k+"_mae"])
