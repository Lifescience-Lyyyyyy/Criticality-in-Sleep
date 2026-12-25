"""Verify manifests and independently aggregate the small tables. No raw data needed."""
import json
from hashlib import sha256
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

A=Path(__file__).resolve().parent
R=A/"results"

def read(name):
    return json.loads((R/(name+".json")).read_bytes())

for name,h in read("inputs").items():
    assert sha256((A.parents[1]/name).read_bytes()).hexdigest()==h
data=read("counts")
assert len(data)==len({r["asset"] for r in data})==60
sites=[s for s in read("sites") if len(s.get("starts",[]))>=30]
assert len(sites)==4 and sum(len(s["starts"]) for s in sites)==1051
assert len(read("contacts"))==8
c=pd.read_csv(R/"control_sessions.csv")
for s in sites:
    q=[r for r in read("contacts") if r["asset"]==s["asset"]]
    assert {r["channel"] for r in q}=={102,118}
    for r in q:
        assert r["channel"] in s["cortex"] and len(s["starts"])==r["nrem"]+len(r["bad_n"])
        assert 0<r["wake_rel"]<1 and 0<r["nrem_rel"]<1
    used=len(s["starts"])-len(set(q[0]["bad_n"]+q[1]["bad_n"]))
    assert used>=30 and set(c[c.asset==s["asset"]].blocks)=={used}
assert (c.groupby("asset").condition.nunique()==4).all() and c.asset.nunique()==22

def verify(source,keys,table,metrics):
    expected=source.groupby(keys)[metrics].mean()
    actual=pd.read_csv(R/(table+".csv")).set_index(keys)[metrics].sort_index()
    pd.testing.assert_frame_equal(expected,actual,check_exact=False,atol=1e-10)
    return actual.reset_index()

metrics=["same","gap","r2","ref1","ref2","ref1_null","ref2_null"]
animals=verify(c,["group","target","animal","condition"],"control_animals",metrics)
verify(animals,["group","condition"],"control",metrics)
s=pd.read_csv(R/"single_sessions.csv")
assert s.asset.nunique()==38 and len(s)==76 and np.allclose(s.within-s.between,s.delta)
both=pd.concat([s,s.assign(day="combined")])
m=verify(both,["day","window","animal"],"single_animals",["delta","within","between","pooled","anchor"])
verify(m,["day","window"],"single",["delta","within","between","pooled","anchor"])
for row in pd.read_csv(R/"single.csv").itertuples():
    x=m[(m.day==row.day)&(m.window==row.window)].delta
    loo=[x.drop(j).mean() for j in x.index]
    p=np.mean([abs(np.dot(x,signs))>=abs(x.sum())-1e-12 for signs in product([-1,1],repeat=len(x))])
    assert np.allclose([row.lo,row.hi,row.p,row.positive],[min(loo),max(loo),p,(x>0).sum()])
print("Verified input digests, common block masks, animal weighting, omissions and exact tests.")


x=pd.read_csv(R/"matched_sessions.csv")
assert len(x)==29*2*4 and (x.groupby("asset").k.nunique()==1).all()
y=x.groupby(["window","animal","separate"]).delta.mean().unstack()
z=pd.read_csv(R/"matched_animals.csv").set_index(["window","animal"])
assert np.allclose(y,z[y.columns])
assert np.allclose(y.both,pd.read_csv(R/"site_animals.csv").delta)
verify(x[x.window=="same"],["animal","separate"],"localization",["dg","ca3","delta","across"])
p=animals.pivot(index=["group","animal"],columns="condition",values=metrics)
extra=pd.read_csv(R/"added.csv").set_index(["group","animal"])
for col in extra:
    name,baseline=col.split("_vs_")
    assert np.allclose(p[(name,"both")]-p[(name,baseline)],extra[col])
print("Verified matched subsets and incremental results.")
