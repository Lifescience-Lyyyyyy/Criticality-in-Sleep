"""Verify the archived small tables without reopening any recordings."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent/"results"


def table(name):
    return pd.read_csv(R/(name+".csv"))


def read(name):
    return json.loads((R/(name+".json")).read_bytes())


def inputs():
    for f,h in read("inputs").items():
        assert sha256((R.parents[2]/f).read_bytes()).hexdigest()==h,f
    g=table("dispersion")
    assert len(g)==624 and g.asset.nunique()==38 and g.animal.nunique()==7
    keys=["sample","animal","asset","state","band"]
    p=table("loadings")
    assert not p.duplicated(keys+["unit"]).any()
    assert np.abs(p.groupby(keys)[["a","b"]].mean()).max().max()<1e-10
    sig=p.assign(product=p.a*p.b).groupby(keys)["product"].agg(["sum","count"])
    assert np.allclose(sig["sum"]/(sig["count"]-1),g[g.cut=="clean"].set_index(keys).loc[sig.index,"stable"])
    h=table("tests").dropna(subset=["holm"]).sort_values("p_flip")
    assert len(h)==6 and np.allclose(h.holm,np.minimum(1,np.maximum.accumulate(h.p_flip.values*np.arange(6,0,-1))))
    w=table("weights_dg")
    assert len(w)==56 and all(x.test not in x.training.split("|") and len(set(x.training.split("|")))==6 for x in w.itertuples())
    v=table("synchrony")
    ix=["sample","state","band"]
    old=pd.read_csv(R.parents[1]/"fast_sharing/results/correlation_summary.csv").set_index(ix)
    assert np.allclose(old.sort_index()[["combined","rhythmic"]],v[v.model=="combined"].set_index(ix).sort_index()[["base","osc"]])
    print("Inputs, split covariance, test family, training folds and prior correlations verified")


def results():
    rc=read("hetero_receipt")
    assert rc["input_sha256"]==sha256((R/"hetero.json").read_bytes()).hexdigest()
    assert "R2024b" in rc["matlab"] and rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507"
    fits=table("hetero_fits")
    assert rc["valid"]==rc["fits"]==len(fits)==1384 and fits.valid.all()
    prior=pd.read_csv(R.parents[1]/"three_model/results/triad_fits.csv").set_index(["id","order"]).d2
    diffs=[abs(r.d2-prior.loc[r.id[6:],r.order]) for r in fits.itertuples() if r.id.startswith("audit_")]
    assert len(diffs)==16 and max(diffs)<1e-5
    plan=table("forecast_dg")
    d=table("distance")
    assert len(d)==696 and len(plan)==348
    idx=["asset","area","state","seconds"]
    for p in (5,10):
        t=d[d.order==p].set_index(idx).loc[plan.set_index(idx).index]
        f=fits[fits.order==p].set_index("id").d2
        for m in ("halves","fastonly","stationary","shifted"):
            dg=plan.area=="DG"
            assert (plan.loc[~dg,m]==plan.loc[~dg,"combined"]).all()
            assert np.allclose(f.loc[plan.loc[dg,m]],t[m][dg.values],atol=1e-10,rtol=0)
            assert (t[m][~dg.values]==t.combined[~dg.values]).all()
    y=table("animals").set_index(["sample","order","animal","term","part"])
    assert np.allclose(y.xs("early",level="part")+y.xs("late",level="part"),y.xs("total",level="part"))
    for r in table("errors").itertuples():
        g=y.xs((r.sample,r.order,r.term,r.part),level=("sample","order","term","part"))
        assert len(g)==r.n and np.isclose(abs(g[r.model]-g.clean).mean(),r.mae,atol=1e-10)
    a=table("scale_animals")
    assert len(a)==21 and np.allclose(a.scaled,a.rem+a.scale**2*a.nrem-2*a.scale*a.cross)
    print("1,384 fits, 16 anchors, unchanged CA3, window scores and scaling verified")


if __name__=="__main__":
    inputs()
    results()
