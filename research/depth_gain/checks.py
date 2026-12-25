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
    c=table("coverage")
    assert len(c)==78 and c.asset.nunique()==38 and c.animal.nunique()==7
    assert c.groupby(["sample","phase"]).used.sum().to_dict()=={
        ("reserve","NREM"):4451,("other","NREM"):3520,("paired","NREM"):466,("paired","REM"):378}
    p=table("coeff")
    assert len(p)==84 and all(u.test not in u.training and len(set(u.training.split("|")))==6 for u in p.itertuples())
    q=table("modulation")
    assert q.holm.notna().sum()==3
    d=table("design")
    assert len(d)==348 and len(read("depth"))==704
    assert (d[d.seconds==5][["fixed","vary","shift"]].nunique(axis=1)==1).all()
    assert not d.duplicated(["asset","state","area","seconds"]).any()
    print("Verified coverage, folds, tests and predictions")

def results():
    rc=read("depth_receipt")
    assert rc["input_sha256"]==sha256((R/"depth.json").read_bytes()).hexdigest()
    assert "R2024b" in rc["matlab"] and rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507"
    fits=table("depth_fits")
    assert rc["valid"]==rc["fits"]==len(fits)==1408 and fits.valid.all()
    prior=R.parents[1]/"three_model/results/triad_fits.csv"
    old=pd.read_csv(prior).set_index(["id","order"]).d2
    errors=[abs(r.d2-old.loc[r.id[6:],r.order]) for r in fits.itertuples() if r.id.startswith("audit_")]
    assert len(errors)==16 and max(errors)<1e-5
    d=table("distances")
    assert len(d)==696 and np.allclose(d.nrem_only,np.where(d.state=="NREM",d.vary,d.fixed))
    assert np.allclose(d.query("seconds==5").vary,d.query("seconds==5").gain)
    q=table("animals")
    cols=["clean","fixed","gain","vary","shift","nrem_only"]
    y=q.set_index(["sample","order","animal","term","part"])[cols]
    assert np.allclose(y.xs("early",level="part")+y.xs("late",level="part"),y.xs("total",level="part"))
    for r in table("errors").itertuples():
        g=y.xs((r.sample,r.order,r.term,r.part),level=("sample","order","term","part"))
        assert len(g)==r.n and np.isclose(abs(g[r.model]-g.clean).mean(),r.mae,atol=1e-10)
    assert len(table("timing"))==116 and len(table("subsampling"))==2
    adjacent=table("matched")
    assert len(adjacent)==40 and adjacent.asset.nunique()==20 and adjacent.separation.min()>=40-1e-7
    assert (adjacent.groupby(["area","animal"]).disjoint.mean().loc["DG"]<0).all()
    print("Verified 1,408 fits, 16 anchors, contrasts, MAEs and diagnostic coverage")


if __name__=="__main__":
    inputs()
    results()
