"""Fast checks on existing small tables only."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent/"results"


def read(key):
    return json.loads((R/(key+".json")).read_text())


def table(key):
    return pd.read_csv(R/(key+".csv"))


def inputs():
    for f,h in read("inputs").items():
        assert sha256((R.parents[2]/f).read_bytes()).hexdigest()==h,f
    c=pd.DataFrame(read("verified"))
    assert len(c)==78 and c.asset.nunique()==38 and c.animal.nunique()==7
    assert c.groupby(["sample","state"]).blocks.sum().to_dict()=={
        ("reserve","NREM"):4583,("other","NREM"):3651,("paired","NREM"):505,("paired","REM"):505}
    p=table("parameters")
    assert len(p)==42 and all(u.test not in u.training and len(set(u.training.split("|")))==6 for u in p.itertuples())
    assert ((p.X**2-p.D*p.C)<1e-12).all() and p[["D","C","X"]].min().min()>=0
    assert len(table("timing"))==468 and len(table("power"))==312
    d=table("forecast")
    assert len(d)==348 and len(read("lag"))==1084
    assert not d.duplicated(["asset","state","area","seconds"]).any()
    print("Verified coverage, training folds, amplitudes and forecasts")


def results():
    rc=read("lag_receipt")
    assert rc["input_sha256"]==sha256((R/"lag.json").read_bytes()).hexdigest()
    assert "R2024b" in rc["matlab"] and rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507"
    fits=table("lag_fits")
    assert rc["valid"]==rc["fits"]==len(fits)==2168 and fits.valid.all()
    prior=R.parents[1]/"three_model/results/triad_fits.csv"
    old=pd.read_csv(prior).set_index(["id","order"]).d2
    errors=[abs(r.d2-old.loc[r.id[6:],r.order]) for r in fits.itertuples() if r.id.startswith("audit_")]
    assert len(errors)==16 and max(errors)<1e-5
    d=table("distances")
    assert len(d)==696 and d.full.notna().sum()==320
    obs=pd.read_csv(R.parents[1]/"depth_gain/results/distances.csv")
    keys=["order","asset","state","area","seconds"]
    cols=["clean","gain","vary"]
    assert np.allclose(d.set_index(keys)[cols].sort_index(),obs.set_index(keys)[cols].sort_index())
    q=table("animals")
    cols+=["amplitude","decay","lag","mean_train"]
    y=q.set_index(["sample","order","animal","term","part"])[cols]
    assert np.allclose(y.xs("early",level="part")+y.xs("late",level="part"),y.xs("total",level="part"))
    for r in table("errors").itertuples():
        g=y.xs((r.sample,r.order,r.term,r.part),level=("sample","order","term","part"))
        assert len(g)==r.n and np.isclose(abs(g[r.model]-g.clean).mean(),r.mae,atol=1e-10)
    v=table("deletion")
    assert len(v)==10 and np.allclose(v.full-v.remove,v.change)
    t=table("fine_summary").query("control=='aligned'")
    j=t.merge(table("timing_summary"),on=["sample","state","link"])
    assert len(j)==8 and np.allclose(j.asym_x,j.asym_y)
    b=table("bias_animals")
    assert np.allclose(b.predicted-b.observed,b.bias)
    pairs=b.query("part=='shared'").merge(table("power_animals").query("cut=='clean'"),
        on=["sample","state","animal","area"])
    assert len(pairs)==38 and np.allclose(pairs.observed,pairs.shared)
    assert len(table("kernel_timing"))==42
    print("Verified 2,168 fits, 16 anchors, prior baselines, MAEs, deletions and lag checks")


if __name__=="__main__":
    inputs()
    results()
