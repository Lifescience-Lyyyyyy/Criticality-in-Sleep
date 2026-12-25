"""Run at any working directory. Only the exported tables and frozen source hashes are needed."""
import json
from hashlib import sha256
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent/"results"
old=R.parents[1]/"dg_steps"/"results"
for path,h in json.load(open(R/"inputs.json")).items():
    assert sha256((R.parents[2]/path).read_bytes()).hexdigest()==h
rows=json.load(open(R/"pairs.json"))
prev={r["asset"]:r for r in json.load(open(old/"selected.json"))}
paired=pd.read_csv(old/"control_sessions.csv").set_index("asset")
assert len(rows)==len({r["asset"] for r in rows})==79
for r in rows:
    if r["area"]!="explore":
        q=prev[r["asset"]]
        assert q["starts"]==r["starts"] and q["arrays"]["counts"]==r["hashes"][r["area"]]
        assert q["sha256"]==r["sha256"]
    if r["area"]=="CA3":
        assert paired.loc[r["asset"],"ca1_hash"]==r["hashes"]["CA1"]
    ids=sum(r["units"].values(),[])
    assert len(ids)==len(set(ids))
    assert min(np.diff(r["starts"]))>19.999
assert all(not e["hits"] for e in json.load(open(R/"mapping.json"))[-1]["stimulus"])
print("79 recordings including 56 CA3/CA1 pairs checked.")

def read(name):
    return pd.read_csv(R/(name+".csv"),dtype={"cohort":str})

s=read("lag_sessions")
assert np.allclose(s.full-s.remote,s.left) and np.allclose(s.own-s.left,s.reduction)
v=read("lag_animals")
keys=["target","ref","mode","cohort","animal"]
assert np.allclose(s.groupby(keys).left.mean(),v.set_index(keys).sort_index().left)
m=v[(v.ref=="CA1")&(v["mode"]=="main")]
assert m.animal.nunique()==len(m)==12 and (m.train==11).all()
assert (m.left>0).all()
t=read("tests")
for test in t.itertuples():
    x=m[test.test].values
    signs=np.array(list(product([1,-1],repeat=len(x))))
    assert np.isclose((abs(signs@x)>=abs(sum(x))-1e-10).mean(),test.p)
assert np.allclose(t.holm,np.maximum.accumulate(t.p.values*[2,1]).clip(max=1))
q=read("extra_animals")
assert np.allclose(q[q["mode"]=="main"].set_index("animal").loc[m.animal,"after_ca1"],m.left)
f=read("time_animals")
assert np.allclose(f.near_unique,f.both-f.far) and np.allclose(f.far_unique,f.both-f.near)
assert np.allclose(f.difference,f.near-f.far) and len(f)==24
print("History controls, animal-level tests and lag comparisons checked.")

dg=read("bridge_sessions")
previous=pd.read_csv(old/"sensitivity.csv").query("scope=='all'").set_index("asset")
assert dg.animal.nunique()==7 and len(dg)==26
for name,col in [("raw","long_raw"),("adjusted","long")]:
    z=dg[dg.term==name]
    assert np.allclose(z.actual,previous.loc[z.asset,col])
assert np.allclose(dg.actual,dg.pred+dg.residual)
cal=read("calibration")
assert np.allclose((cal.early+cal.late)/2,dg.set_index(["asset","term"]).loc[list(zip(cal.asset,cal.term)),"actual"])
assert np.allclose(cal.late,cal.pred+cal.remaining) and len(cal)==52
marks=read("markers")
locked=read("locked_sessions")
assert len(marks)==len(locked)==18 and set(marks.asset)==set(locked.asset)
assert (marks.ratio<1).all() and (marks.full_events>0).all()
assert locked[locked.area=="RSC"].raw.isna().all()
assert set(locked[locked.area=="cortex"].asset)=={r["asset"] for r in rows if r["area"]=="explore"}
assert np.allclose(locked.raw-locked.expected,locked.adjusted,equal_nan=True)
print("DG contrast replay, later blocks and independent markers checked.")
