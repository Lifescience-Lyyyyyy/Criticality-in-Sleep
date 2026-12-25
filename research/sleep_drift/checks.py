"""Check source hashes, balanced observations, factorial identities and animal summaries."""
from pathlib import Path
from hashlib import sha256
import json
import pandas as pd
import numpy as np

R = Path(__file__).resolve().parent/"results"
for name in ["inputs","score_inputs","detail_inputs"]:
    for f,h in json.load(open(R/(name+".json"))).items():
        assert sha256((R.parents[2]/f).read_bytes()).hexdigest()==h
rc = json.load(open(R/"drift_receipt.json"))
assert sha256((R/"drift.json").read_bytes()).hexdigest()==rc["input_sha256"]
fit = pd.read_csv(R/"drift_fits.csv")
assert len(fit)==rc["fits"]==952 and fit.valid.sum()==rc["valid"]
assert not fit.duplicated(["id","order"]).any()
sessions = json.load(open(R/"annotations.json"))
assert len({s["asset_id"] for s in sessions})==14 and len({s["animal"] for s in sessions})==7
assert all(s["error"]<1.e-9 for s in json.load(open(R/"sessions.json")))
windows = {(s["day"],s["animal"],b["t"]) for s in sessions if s["refs"] for b in s["blocks"]}
lfp = json.load(open(R/"lfp.json"))
assert len(windows)==len(lfp)==620 and windows=={(s["day"],s["animal"],s["t"]) for s in lfp}
assert all(0<=s["delta"]+s["theta"]<=1 and s["clipped"]==0 for s in lfp)
v = pd.read_csv(R/"parts.csv")
assert len(v)==56 and np.allclose(v.iloc[:,4:8].sum(axis=1),v.total)
assert ((v.between_fraction>=-1.e-9)&(v.between_fraction<=1+1.e-9)).all()
a = pd.read_csv(R/"animals.csv")
assert np.allclose(a.D,a.DG-a.CA3) and np.allclose(a.D,a.REM-a.NREM)
assert np.allclose(a.loc[a["mode"].str.startswith("base"),"D"],0)
assert not a.duplicated(["day","order","mode","animal"]).any()
for r in pd.read_csv(R/"summary.csv").itertuples():
    q = a[(a.day==r.day)&(a.order==r.order)&(a["mode"]==r.mode)]
    assert len(q)==r.n==q.animal.nunique() and np.isclose(q.D.mean(),r.D)
assert pd.read_csv(R/"simulation.csv").max_error.max()<.008
m = pd.read_csv(R/"micro_animals.csv")
assert not m.duplicated(["day","animal","state","area","term"]).any()
assert m.loc[m.term=="delta","animal"].size==52
assert m.splits.max()<=32
print("Checked 14 matched sessions, 620 LFP windows, simulation, paired contrasts, scores and hashes.")

dc = json.load(open(R/"detail_receipt.json"))
assert sha256((R/"detail.json").read_bytes()).hexdigest()==dc["input_sha256"]
f = pd.read_csv(R/"detail_fits.csv")
assert len(f)==dc["fits"]==1008 and f.valid.sum()==dc["valid"]
assert not f.duplicated(["id","order"]).any()
source = {r["asset_id"]:r for r in sessions}
runs = json.load(open(R/"continuous.json"))
assert len(runs)==len(source)==14
for r in runs:
    s = source[r["asset"]]
    assert len(r["NREM"])==len(r["REM"])==r["n"]>0
    for state in ["NREM","REM"]:
        starts = r[state]
        assert np.all(np.diff(starts)>=120)
        for t in starts:
            assert any(tag.upper()==state and lo<=t and hi>=t+120 for lo,hi,tag in s["epochs"])
details = pd.read_csv(R/"detail_animals.csv")
assert len(details)==196 and set(details.model)=={"stationary","dense"}
assert not details.duplicated(["day","animal","order","model","scale"]).any()
for r in pd.read_csv(R/"detail_summary.csv").itertuples():
    q = details[(details.day==r.day)&(details.order==r.order)&(details.model==r.model)&(details.scale==r.scale)]
    assert len(q)==r.n==7 and np.isclose(q.D.mean(),r.D)
assert np.allclose(details.D,details.REM-details.NREM)
assert np.allclose(details.D,details.DG-details.CA3)
ds = pd.read_csv(R/"ds_animals.csv")
assert len(ds)==28 and not ds.duplicated(["day","animal","order"]).any()
assert np.allclose(ds.D_change,ds.D_event-ds.D_sham)
assert np.allclose(ds.D_change,ds.CA3-ds.DG)
assert set(ds.animal)==set(details.animal)
print("All 14 continuous pairs verified, with",sum(x["n"] for x in runs),"120 s runs per state.")

change = pd.read_csv(R/"window_changes.csv")
assert len(change)==112 and np.allclose(change.gap,change.DG-change.CA3)
for label,d,k in [("observed",a,"mode"),("stationary",details[details.model=="stationary"],"scale")]:
    idx = ["day","animal","order"]
    d = d.set_index(idx+[k])[["NREM","REM"]]
    gap = change[change.source==label].pivot(index=idx,columns="state",values="gap")
    delta = d.xs("2" if k=="mode" else 2,level=k)-d.xs("20" if k=="mode" else 20,level=k)
    assert gap.index.equals(delta.sort_index().index) and np.allclose(gap,delta.sort_index())
print("Window differences match the original and stationary contrasts for all animals.")
