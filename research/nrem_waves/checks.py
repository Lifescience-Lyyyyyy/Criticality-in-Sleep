"""Validate the reported contrasts against the pinned inputs and independent identities."""
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent/"results"
for name in ["inputs","score_inputs","held_inputs"]:
    for f,h in json.loads((R/(name+".json")).read_bytes()).items():
        assert sha256((R.parents[2]/f).read_bytes()).hexdigest()==h


def receipt(name,n):
    info = json.load(open(R/(name+"_receipt.json")))
    assert info["input_sha256"]==sha256((R/(name+".json")).read_bytes()).hexdigest()
    fits = pd.read_csv(R/(name+"_fits.csv"))
    assert info["fits"]==len(fits)==n and info["valid"]==fits.valid.sum()
    assert not fits.duplicated(["id","order"]).any() and fits.valid.all()


receipt("waves",1008)
p = pd.read_csv(R/"power.csv")
assert len(p)==56 and p.error.max()<1.e-9
assert not p.duplicated(["animal","day","state","area"]).any()
s = pd.read_csv(R/"changes.csv")
keys = ["day","order","state"]
assert len(s)==56 and not s.duplicated(keys+["animal"]).any()
assert np.allclose(s.observed,s.selfshort+s.long_avg+s.shared_avg+s.alignment)
assert np.allclose(s.full,s.own+s.slow_avg+s.fast_avg)
assert np.allclose(s.interaction,s.long_given_shared-s.long_given_self)
base = pd.read_csv(R.parents[1]/"sleep_drift/results/window_changes.csv")
j = keys+["animal"]
for source,k in [("observed","observed"),("stationary","short")]:
    u = base[base.source==source].set_index(j).gap.sort_index()
    v = s.set_index(j)[k].sort_index()
    assert u.index.equals(v.index) and np.allclose(u,v)
summary = pd.read_csv(R/"summary.csv").set_index(keys).sort_index()
assert (summary.n==7).all()
assert np.allclose(summary.drop(columns="n"),s.groupby(keys).mean(numeric_only=True))
print("Verified inputs, MATLAB fits, prior endpoints and animal-level decompositions.")

receipt("held",392)
t = pd.read_csv(R/"readout.csv")
assert len(t)==224 and np.isfinite(t.r2).all()
for row in t.itertuples():
    train = t[(t.day=="first")&(t.source=="data")&(t.area==row.area)&(t.state==row.state)&
              (t.model==row.model)&(t.animal!=row.animal)]
    assert train.animal.nunique()==len(train)==6 and np.isclose(row.gain,train.xy.sum()/train.xx.sum())
    assert np.isclose(row.r2,2*row.gain*row.xy-row.gain**2*row.xx)
h = pd.read_csv(R/"held_animals.csv")
assert len(h)==28 and not h.duplicated(["animal","day","order"]).any()
for model in ("wave","step"):
    assert np.allclose(h[model+"_extra"],h.data-h["data_"+model]-h.phase+h["phase_"+model])
u = pd.read_csv(R/"held_summary.csv").set_index(["day","order"])
assert np.allclose(u,h.groupby(["day","order"]).mean(numeric_only=True))
print("Verified 224 disjoint rate readouts, leave-one-mouse-out gains and split-population scores.")

past = pd.read_csv(R/"history.csv")
assert len(past)==56 and not past.duplicated(["animal","day","area","state"]).any()
assert np.allclose(past.older,past.history-past.recent)
assert np.allclose(past.common,past.both-past.history)
assert np.allclose(past.adaptive,past.step_past-past.history)
assert np.allclose(past.adaptive_cond,past["all"]-past.both)
future = pd.read_csv(R/"transfer.csv")
assert len(future)==70 and np.allclose(future.paired_error,(future["first"]-future.target).abs())
print("Verified history and cross-date comparisons.")
