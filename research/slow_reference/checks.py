"""Offline integrity, matched sampling and mouse averaging checks (no raw data)."""
import json
from hashlib import sha256
from pathlib import Path
import pandas as pd
import numpy as np
from score import KEYS, METRICS

A = Path(__file__).resolve().parent
R = A/"results"
for path, h in json.loads((R/"inputs.json").read_bytes()).items():
    assert sha256((A.parents[1]/path).read_bytes()).hexdigest()==h
source = json.loads((A.parent/"slow_gain/results/reserved.json").read_bytes())
external = json.loads((A.parent/"shared_rate/results/pairs.json").read_bytes())
old = {x["asset"]:x for x in source+[x for x in external if x["area"]=="explore"]}
rows = json.loads((R/"reference.json").read_bytes())
assert len(old)==len(rows)==42
for r in rows:
    u = old[r["asset"]]
    assert (u["sha256"],u["animal"],len(u["starts"]))==(r["sha256"],r["animal"],r["blocks"])
ok = [r for r in rows if r["status"]=="ok"]
assert len(ok)==41 and sum(x["blocks"] for x in ok if x["day"]!="unstaged")==8234
s,m,t = [pd.read_csv(R/(name+".csv")) for name in ("sessions","animals","summary")]
assert set(s.asset)=={x["asset"] for x in ok}
assert (s.groupby(["asset","subset","reference"]).size()==2).all()
assert (s.groupby(["asset","subset"]).per_group.nunique()==1).all()
assert (s.units>=2*s.per_group).all() and s.per_group.min()>=2
assert np.allclose(s.net,s.r-s.null) and np.allclose(s.gap_net,s.gap-s.gap_null)
for r in ok:
    if r["day"]=="unstaged":
        continue
    for a in ("DG","CA3"):
        v = s[(s.asset==r["asset"])&(s.area==a)]
        assert (v[v.subset=="off_shank"].units==np.sum(np.array(r[a])!=r["shank"])).all()
        if (v.subset=="separate").any():
            assert len(set(r[a]))>=2
assert set(m[m.day=="combined"].animal).isdisjoint(m[m.day=="unstaged"].animal)
def compare(expected,got,keys):
    pd.testing.assert_frame_equal(expected.groupby(keys)[METRICS].mean().sort_index(),
                                  got.set_index(keys)[METRICS].sort_index(),check_exact=False,atol=1e-11)
compare(pd.concat([s,s[s.day!="unstaged"].assign(day="combined")]),m,KEYS+["animal"])
compare(m,t,KEYS)
for k,group in m.groupby(KEYS):
    u = t.set_index(KEYS).loc[k]
    assert len(group)==u.n and u.net_pos==(group.net>0).sum()
    if len(group)>1:
        loo = [group.drop(i).net.mean() for i in group.index]
        assert np.allclose([min(loo),max(loo)],[u.net_min,u.net_max])
print("Verified input digests, eligible blocks, population matching, mouse means and omissions.")


a = pd.read_csv(R/"aligned_sessions.csv")
f = pd.read_csv(R/"fields_sessions.csv")
def anchor(left,right,k,j):
    d = left.merge(right,on=["asset","area","subset"],validate="1:1",suffixes=("_first","_last"))
    assert len(d)==len(left)==len(right) and np.allclose(d[k],d[j],atol=1e-10)
anchor(a[a.model=="original"],s[s.reference=="joint"],"net_first","gap_net")
anchor(a[(a.model=="segmented")&(a.subset=="all")&(a.day!="unstaged")],
       f.assign(subset="all"),"net","opposite")
for x,keys,cols,path in [(a,["day","subset","area","animal","model"],["net"],"aligned_animals"),
                         (f,["day","area","animal"],["opposite","relative","absolute","both"],"fields_animals")]:
    all_days = pd.concat([x,x[x.day!="unstaged"].assign(day="combined")])
    calc = all_days.groupby(keys)[cols].mean()
    kept = pd.read_csv(R/(path+".csv")).set_index(keys)[cols].sort_index()
    pd.testing.assert_frame_equal(calc,kept,check_exact=False,atol=1e-11)
for row in pd.read_csv(R/"gains.csv").dropna(subset=["ratio"]).itertuples():
    g = m[(m.day==row.day)&(m.subset==row.subset)&(m.reference==row.reference)]
    v = g.pivot(index="animal",columns="area",values="scaled")
    assert row.positive==(v.DG>v.CA3).sum()
    ratios = [v.drop(i).DG.mean()/v.drop(i).CA3.mean() for i in v.index]
    assert np.allclose([v.DG.mean()/v.CA3.mean(),min(ratios),max(ratios)],[row.ratio,row.lo,row.hi])
print("Verified the two alignment anchors, per-animal sensitivity scores and gain ratios.")
