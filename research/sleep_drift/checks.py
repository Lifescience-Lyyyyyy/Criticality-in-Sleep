"""Check source hashes, balanced observations, factorial identities and animal summaries."""
from pathlib import Path
from hashlib import sha256
import json
import pandas as pd
import numpy as np

R = Path(__file__).resolve().parent/"results"
for name in ["inputs","score_inputs"]:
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
