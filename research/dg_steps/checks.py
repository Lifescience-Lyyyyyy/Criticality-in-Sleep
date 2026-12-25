"""Replay the sample and effect accounting from the archived small tables."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent/"results"
for file,h in json.load(open(R/"inputs.json")).items():
    assert sha256((R.parents[2]/file).read_bytes()).hexdigest()==h
old = json.load(open(R.parents[1]/"sleep_drift/results/sessions.json"))
animals = {s["animal"] for s in old}
assert len(animals)==7
plan = json.load(open(R/"plan.json"))
pool = {x["asset_id"]:x for a in plan.values() for x in a}
selected = json.load(open(R/"selected.json"))
assert len(pool)==len(selected)==sum(map(len,plan.values()))
assert len({x["asset"] for x in selected})==len(selected)
dg,ca = set(),set()
seen = set()
for r in selected:
    p = pool[r["asset"]]
    assert p["ds"]==r["ds"] and p.get("sha256",r["sha256"])==r["sha256"]
    assert len(r["sha256"])==64
    if not r["eligible"]:
        continue
    assert p["path"] not in seen
    seen.add(p["path"])
    assert min(np.diff(r["starts"]))>=20-1.e-8
    assert len(set(r["units"]))==len(r["units"]) and r["spikes"]>0
    if r["area"]=="DG":
        dg.add(r["asset"])
        assert (r["day"]=="new")==(r["animal"] not in animals)
        assert p["refs"]==[r["reference"]] and len(r["units"])>=15
        assert len(r["starts"])==6*len(p["chosen"])
        assert np.allclose(np.diff(np.array(r["starts"]).reshape(-1,6),axis=1),20)
    else:
        ca.add(r["asset"])
        assert (r["day"]=="date")==(r["animal"] in animals)
        assert r["asset"] not in {x["asset"] for x in old}
        assert 6<=len(r["starts"])<=30 and len(r["units"])>=10
        assert p["ds"]!="000218"
print(len(dg),"DG and",len(ca),"CA3 session keys and input hashes verified.")
print(pd.DataFrame([dict(cohort=r["day"],animal=r["animal"],n=len(r["starts"])) for r in selected if r["eligible"]]).groupby("cohort").agg({"animal":["nunique","size"],"n":"sum"}))

s=pd.read_csv(R/"dg_sessions.csv")
assert set(s.asset)==dg and not s.duplicated(["asset","direction"]).any() and len(s)==3*len(dg)
assert np.allclose(s.off-s.jitter,s.excess)
assert ((s.h>=5)&(s.h<=12)&(s.candidates<=36*s.blocks)).all()
v=s.pivot(index="asset",columns="direction",values="candidates")
assert (v.up+v.down==v.both).all()
by=pd.read_csv(R/"dg_animals.csv")
d=by[by.direction=="both"].set_index("animal").sort_index()
assert len(d)==14 and (d.rate>0).sum()>len(d)/2 and d.rate.mean()>0
t=pd.read_csv(R/"tests.csv")
for k in ["rate","off","excess","delta","logdelta"]:
    assert np.allclose(d[k],s[s.direction=="both"].groupby("animal")[k].mean())
for r in t.itertuples():
    v=d[r.target].to_numpy()
    signs=1-2*((np.arange(2**len(v))[:,None]>>np.arange(len(v)))&1)
    assert np.isclose(v.mean(),r.mean) and np.isclose((abs(signs@v)>=abs(v.sum())-1.e-12).mean(),r.p)
assert np.allclose(np.maximum.accumulate(np.sort(t.p)*[2,1]).clip(max=1),np.sort(t.holm))
print("Independent groups, animal-level contrasts and exact test checks passed.")

a=pd.read_csv(R/"ca_sessions.csv")
assert len(a)==len(ca)*4 and set(a.asset)==ca and not a.duplicated(["asset","mode"]).any()
assert np.allclose(a.history-a.recent,a.older)
tab=pd.read_csv(R/"ca_animals.csv")
keys=["cohort","animal","mode"]
for k in ["recent","history","older","conditional"]:
    assert np.allclose(a.groupby(keys)[k].mean(),tab.set_index(keys)[k].sort_index())
assert np.allclose(a[a["mode"]=="main"].sort_values("asset").recent,
                   a[a["mode"]=="shuffled"].sort_values("asset").recent)
print("External transfers and block controls verified.")
sensitivity = pd.read_csv(R/"sensitivity.csv")
j = sensitivity[sensitivity.scope=="all"].set_index("asset")
u = s[s.direction=="both"].set_index("asset").loc[j.index]
assert len(j)==len(dg) and np.allclose(j.strict,u.excess) and np.allclose(j.logdelta,u.logdelta)
assert np.allclose(sensitivity.total_silent,sensitivity.relaxed+sensitivity.long)
assert s[s.direction=="both"].overlap.sum()==45
assert sensitivity[sensitivity.scope=="nonoverlap"].n.sum()==690
assert len({r["arrays"]["counts"] for r in selected if r["eligible"]})==len(dg)+len(ca)
print("All retained count arrays distinct. Both silence definitions and overlap controls checked.")

q = pd.read_csv(R/"control_sessions.csv")
external = a[(a["mode"]=="main")&a.cohort.str.startswith("mouse")].set_index("asset")
assert len(external)==len(q)==56 and np.allclose(q.ordered,external.loc[q.asset].older)
assert q.ca1.notna().all() and np.allclose(q.ca3-q.ca1,q.difference)
c = pd.read_csv(R/"control_animals.csv")
metrics = ["ordered","reverse","flat","trained_mean","ca3","ca1","difference"]
assert len(c)==12 and np.allclose(c.set_index(keys[:2])[metrics].sort_index(),q.groupby(keys[:2])[metrics].mean())
m = pd.read_csv(R/"ca_summary.csv")
assert len(m)==80
scores = tab[tab.cohort.str.startswith("mouse")&(tab["mode"]=="main")]
t = m[(m.cohort=="external_mice")&(m["mode"]=="main")&(m.term=="older")].iloc[0]
assert t.n==len(scores)==12 and np.isclose(t["mean"],scores.older.mean()*100)
assert t.positive==(scores.older>0).sum()
extra = pd.read_csv(R/"long_checks.csv")
five = extra[extra.h==5]
assert set(five.asset)==dg and len(five)==len(dg)
totals = five.groupby("animal")[["observed","expected"]].sum()
assert (totals.expected>0).all() and np.isclose((totals.observed/totals.expected).mean(),.8317974882)
print("Matched CA1 controls, history ordering and cohort estimates verified.")
