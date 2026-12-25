"""Offline checks of archived comparisons, projections and dates."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

A=Path(__file__).resolve().parent
R=A/"results"
F=A.parent/"feedback_modes/results"
Q=A.parent/"three_model/results"
for path,h in json.loads((R/"inputs.json").read_bytes()).items():
    assert sha256((A.parents[1]/path).read_bytes()).hexdigest()==h
old={r["asset_id"]:r["times"]["NREM"] for k in ("sources","repeat_sources")
     for r in json.loads((A.parent/"paired_regions/results"/(k+".json")).read_bytes()) if r["ds"]=="000003"}
old.update({r["asset"]:r["starts"]["NREM"] for r in json.loads((F/"extra.json").read_bytes())})
res=json.loads((R/"reserved.json").read_bytes())
assert len(res)==len({r["asset"] for r in res})==39 and len(old)==21
for r in res:
    if r["blocks"]>=12:
        t=np.array(r["starts"])
        assert len(t)==r["blocks"] and np.diff(t).min()>=20-1e-7
        assert (abs(t[:,None]-np.array(old.get(r["asset"],[]))[None,:])>=20-1e-7).all()
    assert (r["day"]=="reserve")==(r["asset"] in old)
s=pd.read_csv(R/"slow.csv")
for r in s.itertuples():
    if r.model=="gain":
        assert np.isclose(r.X_fit**2,r.D_fit*r.C_fit,rtol=1e-9,atol=1e-15)
    if r.model=="local":
        assert r.D_fit>=r.C_fit and r.C_fit==r.X_fit
    if r.model=="equal":
        assert r.D_fit==r.X_fit==r.C_fit
test=pd.read_csv(R/"tests.csv")
assert np.allclose(test.joint,(test.cross+test.within)/2)
for r in pd.read_csv(R/"comparison.csv").itertuples():
    u=test[(test.day==r.day)&(test.tau_s==r.tau_s)].groupby(["animal","model"])[r.metric].mean().unstack()
    assert r.n==len(u) and r.gain_wins==(u.gain<u.local).sum()
    assert np.allclose(np.sqrt(u[["gain","local"]].mean())*1000,[r.gain,r.local])
print("Verified time separation, constraints, animal weighting and covariance scores.")

rc=json.loads((R/"gain_receipt.json").read_bytes())
assert sha256((R/"gain.json").read_bytes()).hexdigest()==rc["input_sha256"]
assert rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507" and "R2024b" in rc["matlab"]
f=pd.read_csv(R/"gain_fits.csv")
assert len(f)==rc["fits"]==rc["valid"] and f.valid.all()
prev=pd.read_csv(Q/"triad_fits.csv")
anchors=f[f.id.str.startswith("audit_")]
assert len(anchors)==16
lookup=prev.set_index(["id","order"]).d2
for r in anchors.itertuples():
    assert abs(lookup[r.id[6:],r.order]-r.d2)<1e-5
models=pd.concat([f.assign(source="gain"),prev.assign(source="triad"),
                  pd.read_csv(F/"modes_fits.csv").assign(source="modes")])
idx=pd.read_csv(R/"plan.csv",dtype={"day":str})
keys=["day","animal","order","area","state","window"]
t=idx.merge(models,on=["source","id"])
assert len(t)==len(idx)*2
raw=t.assign(window=t.seconds.astype(str)).groupby(keys+["kind"]).d2.mean().unstack()
a=pd.read_csv(R/"forecast.csv",dtype={"day":str,"window":str}).set_index(keys).sort_index()
assert np.allclose(a.loc[raw.index,raw.columns],raw,equal_nan=True)
p=pd.read_csv(F/"forecast.csv",dtype={"day":str,"window":str}).set_index(keys)
assert np.allclose(a.loc[p.index,["obs","old","equal","mean"]],p[["obs","old","new","mean"]])
assert a.drop(columns="old").notna().all().all()
for (day,m,order,area,state,w),v in a.iterrows():
    for key,left,right in [("shift","2","20"),("early","5","20"),("late","2","5")]:
        if w==key:
            diff=a.loc[day,m,order,area,state,left]-a.loc[day,m,order,area,state,right]
            assert np.allclose(v,diff,equal_nan=True)
    if area=="gap":
        diff=a.loc[day,m,order,"DG",state,w]-a.loc[day,m,order,"CA3",state,w]
        assert np.allclose(v,diff,equal_nan=True)
    if state=="interaction":
        diff=a.loc[day,m,order,area,"REM",w]-a.loc[day,m,order,area,"NREM",w]
        assert np.allclose(v,diff,equal_nan=True)
print("Verified fit anchors, old and new predictions, window and state differences.")

groups=[c for c in keys if c!="animal"]
eff=pd.read_csv(R/"effects.csv",dtype={"day":str,"window":str}).set_index(groups).sort_index()
for k in ("gain","local","equal","mean","old"):
    err=(a[k]-a.obs).abs().groupby(level=groups).mean()
    assert np.allclose(err,eff[k+"_mae"],equal_nan=True)
ca=pd.read_csv(R/"ca3.csv",dtype={"day":str}).set_index(["day","animal","order"])
for k in ("gain","local"):
    for (day,m,p),v in ca.iterrows():
        fixed=a.loc[day,m,p,"CA3","REM","shift"]["equal"]-a.loc[day,m,p,"CA3","NREM","shift"][k]
        assert np.isclose(fixed,v[k+"_fixedREM"])
    for day,n in (("001695",4),("001880",8)):
        t=eff.loc[day,5,"CA3","interaction","shift"]
        assert t[k+"_sign"]==n and t[k+"_mae"]<t.equal_mae<t.old_mae
assert eff.xs("other").old_sign.isna().all()
print("Verified group errors and external CA3 state comparisons.")
