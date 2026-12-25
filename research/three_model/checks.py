"""Small offline audit of the frozen predictions, animal split and score tables."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

A=Path(__file__).resolve().parent
R=A/"results"
for name,value in json.loads((R/"inputs.json").read_text()).items():
    assert hashlib.sha256((A.parents[1]/name).read_bytes()).hexdigest()==value
rc=json.loads((R/"triad_receipt.json").read_text())
assert rc["input_sha256"]==hashlib.sha256((R/"triad.json").read_bytes()).hexdigest()
assert "R2024b" in rc["matlab"] and rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507"
f=pd.read_csv(R/"triad_fits.csv")
assert f.valid.all() and f.d2.notna().all() and len(f)==rc["fits"]==rc["valid"]
d=pd.read_csv(R/"design.csv",dtype={"day":str})
assert set(f.id)==set(d.id) and not f.duplicated(["id","order"]).any()
keys=["day","animal","asset","state","area","seconds"]
assert d.groupby(keys).model.nunique().eq(8).all() and len(d)==2464
paired=set(d.query("day=='first'").animal)
assert len(paired)==7 and paired==set(d.query("day=='repeat'").animal)
ext=d[~d.day.isin(["first","repeat"])]
assert len(set(ext.animal))==17 and ext.asset.nunique()==49 and not set(ext.animal)&paired
p=pd.read_csv(R/"params.csv")
for row in p.itertuples():
    assert set(row.training.split("|"))==paired-{row.test}
assert p.groupby(["test","model","state"]).global_var.nunique().eq(1).all()
assert (p.coupling.between(0,.98)&p.memory.between(-.5,.95)&(p.global_var>=0)).all()
for w,tail,ref in [(20,"111","dg_ca3_rem/results/dc_fits.csv"),(2,"2","sleep_drift/results/drift_fits.csv")]:
    old=pd.read_csv(A.parent/ref).set_index(["id","order"]).d2
    obs=d[(d.model=="obs")&(d.seconds==w)&d.animal.isin(paired)].merge(f,on="id")
    assert len(obs)==112
    for r in obs.itertuples():
        assert abs(old["_".join((r.day,r.animal,r.area,r.state,tail)),r.order]-r.d2)<1e-5
x=d.merge(f,on="id").groupby(["day","animal","order","area","state","seconds","model"]).d2.mean().unstack()
a=pd.read_csv(R/"animals.csv",dtype={"day":str,"window":str}).set_index(["day","animal","order","area","state","window"])
for idx,q in x.iterrows():
    day,mouse,order,area,state,sec=idx
    out=a.loc[(*idx[:-1],str(sec)),:]
    assert np.allclose(out[q.index],q)
    control=x.loc[("first",slice(None),order,area,state,sec),"obs"]
    assert np.isclose(out["mean"],control[control.index.get_level_values("animal")!=mouse].mean())
for day in ("first","repeat"):
    C=a.xs((day,"gap"),level=["day","area"])
    for state in ("NREM","REM"):
        y=x.xs((day,state),level=["day","state"])
        delta=y.xs(2,level="seconds")-y.xs(20,level="seconds")
        g=delta.xs("DG",level="area")-delta.xs("CA3",level="area")
        assert np.allclose(g,C.xs((state,"shift"),level=["state","window"])[g.columns])
e=pd.read_csv(R/"errors.csv",dtype={"day":str})
for r in e.query("task=='distance'").itertuples():
    q=x.xs((r.day,r.order),level=["day","order"])
    if r.model!="mean":
        assert np.isclose((q.obs-q[r.model]).abs().mean(),r.mae)
print("Verified fit receipt, two orders, disjoint animal folds, mean control, paired G and distance errors.")

a=a.sort_index()
interaction=pd.read_csv(R/"interaction.csv",dtype={"day":str}).set_index(["day","animal","area"])
for p in (5,10):
    for k in ("obs","full","kernel","mean"):
        for (day,mouse,area),r in interaction.iterrows():
            q=a.loc[(day,mouse,p,area),k]
            diff=(q["REM","2"]-q["REM","20"])-(q["NREM","2"]-q["NREM","20"])
            assert np.isclose(diff,r[k+str(p)])
ca=interaction.loc[["001695","001880"]]
assert len(ca)==12 and (ca.obs5>0).all() and (ca.obs10>0).sum()==11
assert (ca.full5<0).all() and (ca.full10>0).all()
print("Verified single-region interactions and external CA3 signs.")
