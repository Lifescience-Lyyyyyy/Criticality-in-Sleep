"""Verify source pins, the factorial cube, and the numerical closure of animal contrasts."""
from pathlib import Path
from hashlib import sha256
import json
from itertools import product

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent/"results"
for name in ("inputs","score_inputs","dc_inputs","four_inputs"):
    for f,h in json.load(open(R/(name+".json"))).items():
        assert sha256((R.parents[2]/f).read_bytes()).hexdigest()==h,f
receipt = json.load(open(R/"dg_receipt.json"))
assert sha256((R/"dg.json").read_bytes()).hexdigest()==receipt["input_sha256"]
sessions = pd.read_json(R/"sessions.json")
assert sessions.animal.nunique()==7 and sessions.asset.nunique()==14 and sessions.error.max()<1.e-9
assert sessions.groupby("animal").day.nunique().eq(2).all()
f = pd.read_csv(R/"dg_fits.csv")
assert f.valid.sum()==receipt["valid"] and len(f)==receipt["fits"]==1120
assert not f.duplicated(["id","order"]).any() and f.groupby("id").size().eq(2).all()
curves = pd.read_json(R/"dg.json",dtype={"mask":str})
assert set(curves.id)==set(f.id)
masks = {f"{i:03b}" for i in range(8)}|{"narrow","uncoupled"}
for _,g in curves.groupby(["animal","day","area","state"]):
    assert set(g["mask"])==masks
d = pd.read_csv(R/"effects.csv")
assert np.allclose(d.total,d[["theta","slow","alignment","residual"]].sum(axis=1))
assert not d.duplicated(["day","animal","metric","target"]).any()
for day,metric in product(("first","repeat"),("AR5","AR10","rebound","rho200")):
    q = d[(d.day==day)&(d.metric==metric)].pivot(index="animal",columns="target",values="total")
    assert np.allclose(q.D,q.REM-q.NREM) and np.allclose(q.D,q.DG-q.CA3)
    print(day,metric,len(q),"complete animals")
print("All matched windows, input hashes, masks and contribution sums verified.")

rc = json.load(open(R/"dc_receipt.json"))
assert sha256((R/"dc.json").read_bytes()).hexdigest()==rc["input_sha256"]
f = pd.read_csv(R/"dc_fits.csv")
assert len(f)==rc["fits"]==448 and f.valid.sum()==rc["valid"]
assert not f.duplicated(["id","order"]).any()
individual = pd.read_csv(R/"centered_animals.csv",dtype={"mask":str})
means = pd.read_csv(R/"centered.csv",dtype={"mask":str})
assert np.allclose(individual.after,individual.REM-individual.NREM)
assert np.allclose(individual.after,individual.DG-individual.CA3)
assert np.allclose(individual.difference,individual.before-individual.after)
assert len(means)==16 and not means.duplicated(["day","mask","order"]).any()
for row in means.itertuples():
    q = individual[(individual.day==row.day)&(individual["mask"]==row.mask)&(individual.order==row.order)]
    assert len(q)==q.animal.nunique()==row.n
    assert np.isclose(q.difference.mean(),row.difference)
    omit = [q[q.animal!=animal].difference.mean() for animal in q.animal]
    assert np.allclose([min(omit),max(omit)],[row.loo_min,row.loo_max])
print("All 16 centered contrasts and leave-one-out ranges verified.")

rc = json.load(open(R/"four_receipt.json"))
assert sha256((R/"four.json").read_bytes()).hexdigest()==rc["input_sha256"]
fit = pd.read_csv(R/"four_fits.csv")
assert len(fit)==rc["fits"]==560 and fit.valid.sum()==rc["valid"]
assert not fit.duplicated(["id","order"]).any()
rows = pd.read_csv(R/"four_animals.csv")
components = ["theta","slow","alignment","between","residual"]
assert np.allclose(rows[components].sum(axis=1),rows.total)
assert rows[rows.model=="joint"].between.notna().all()
assert rows[rows.model=="centered"].between.isna().all()
for model,field in [("joint","before"),("centered","after")]:
    a = rows[(rows.target=="D")&(rows.model==model)]
    b = individual[individual["mask"]=="111"]
    v = a.merge(b,on=["day","animal","order"],validate="1:1")
    assert len(v)==len(a) and np.allclose(v.total,v[field])
print("The 16 combinations close by animal and reproduce the two independent endpoint calculations.")
