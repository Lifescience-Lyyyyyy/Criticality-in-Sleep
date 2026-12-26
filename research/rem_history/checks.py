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
    assert (R/"recovered.csv").read_bytes()==(R.parents[1]/"rem_theta/results/recovered.csv").read_bytes()
    d=table("design")
    j={q["id"]:q for q in read("memory")}
    assert len(d)==800 and len(j)==len(set(d.id))+8
    s=table("recovered").set_index("asset").blocks
    assert (d.test_blocks==d.asset.map(s)//2).all()
    for r in d.itertuples():
        q=j[r.id]
        assert (r.order,r.alternate)==(q["order"],q["alternate_order"])
        assert r.test_blocks*500==q["bins"]
        assert len(q["gamma"])==15
    pars=table("parameters")
    assert len(pars)==160 and np.allclose(pars.iloc[:,7:].sum(axis=1),1)
    assert set(pars.query("model in ['short','slow']").gain)=={0}
    d=table("lags")
    keys=["area","split","seconds","correction"]
    y=d.assign(product=d.early*d.late).groupby(keys+["animal","date"])["product"].mean()
    # Retain animal weighting within every area, window and split.
    cross=y.groupby(level=keys+["animal"]).mean().groupby(level=keys).mean()
    t=table("replication").set_index(keys).loc[cross.index]
    assert np.allclose(cross,t.signal) and np.allclose(t.energy,t.noise+t.signal)
    print("Arrays, independent split sizes, weights and replication identities verified")


def results():
    rc=read("memory_receipt")
    assert rc["input_sha256"]==sha256((R/"memory.json").read_bytes()).hexdigest()
    assert "R2024b" in rc["matlab"] and rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507"
    fits=table("memory_fits")
    assert rc["valid"]==rc["fits"]==len(fits)==2*len(read("memory")) and fits.valid.all()
    prior=pd.read_csv(R.parents[1]/"three_model/results/triad_fits.csv").set_index(["id","order"]).d2
    diffs=[abs(r.d2-prior.loc[r.id[6:],r.order]) for r in fits.itertuples() if r.id.startswith("audit_")]
    assert len(diffs)==16 and max(diffs)<1e-5
    raw=table("design").merge(fits[["id","order","d2"]].rename(columns={"order":"p"}),on="id")
    assert len(raw)==1600 and ((raw.p==raw.order)|(raw.p==raw.alternate)).all()
    ix=["area","p","model","animal","date"]
    a=raw.groupby(ix+["seconds"]).d2.mean().unstack()
    b=table("per_date").set_index(ix).loc[a.index]
    assert np.allclose(a[2],b["2"]) and np.allclose(a[5],b["5"])
    assert np.allclose(a[2]-a[5],b.W) and len(a)==760
    print(len(fits),"fits, higher orders, dates and historical anchors verified")


def evaluate():
    d=table("per_date").rename(columns={"p":"order"})
    scores=table("errors_multi").set_index(["area","order","model"])
    assert len(scores)==40
    for (area,order),g in d.groupby(["area","order"]):
        t=g[g.model=="test"].set_index(["animal","date"])[["2","5","W"]]
        assert len(t)==19 and t.index.get_level_values("animal").nunique()==7
        baseline=t.groupby(level="animal").mean()
        for k in ("mean","both","slow","short","feedback"):
            if k=="mean":
                u=t.copy()
                for i in baseline.index:
                    u.loc[i,:]=baseline.drop(i).mean().values
            else:
                u=g[g.model==k].set_index(["animal","date"])[t.columns]
            err=abs(t-u).groupby("animal").mean().mean()
            row=scores.loc[area,order,k]
            assert np.allclose([err[["2","5"]].mean(),err.W],[row.distance,row.window])
    print("Animal weighting, leave-one-mouse-out benchmark and multi-order errors verified")


def controls():
    z=table("null_draws").groupby(["area","seconds"])
    assert (z.size()==100).all() and len(z)==4
    mean=table("bias_summary").set_index(["area","seconds"])
    assert np.allclose(z.raw.mean(),mean.null_power)
    t=table("shanks")
    assert len(t)==38 and t.small.min()>=1
    a=table("excluded")
    assert len(a)==320 and a.asset.nunique()==20 and np.isfinite(a.excess_mse).all()
    pairs=table("region_gap").query("model=='both'").set_index("order")
    means=table("averages").set_index(["area","model","p"]).W.sort_index()
    for k,m in [("test","observed"),("both","predicted")]:
        assert np.allclose(means.loc["CA3",k]-means.loc["DG",k],pairs[m])
    assert len(table("influence"))==16
    print("Independent-shank, omitted-lag and paired regional controls verified")


if __name__=="__main__":
    inputs()
    results()
    evaluate()
    controls()
