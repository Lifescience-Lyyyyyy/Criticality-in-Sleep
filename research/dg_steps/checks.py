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
print(pd.DataFrame([dict(army=r["day"],animal=r["animal"],n=len(r["starts"])) for r in selected if r["eligible"]]).groupby("army").agg({"animal":["nunique","size"],"n":"sum"}))
