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
    s=table("recovered")
    assert s.asset.nunique()==20 and s.blocks.sum()==505
    assert (R/"recovered.csv").read_bytes()==(R.parents[1]/"rem_substates/results/recovered.csv").read_bytes()
    p=table("windows_theta")
    assert len(p)==962 and (p.signal=="synthetic").sum()==26
    q=table("removal").pivot(index=["area","asset"],columns="signal",values="locked")
    assert len(q)==40 and q.residual.median()<min(q["raw"].median(),q.sham.median())
    print("Source hashes, recovered fields, profile schedule and phase control checked")


def results():
    rc=read("theta_receipt")
    assert rc["input_sha256"]==sha256((R/"theta.json").read_bytes()).hexdigest()
    assert "R2024b" in rc["matlab"] and rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507"
    fits=table("theta_fits")
    assert rc["valid"]==rc["fits"]==len(fits)==2*len(read("theta")) and fits.valid.all()
    prior=pd.read_csv(R.parents[1]/"three_model/results/triad_fits.csv").set_index(["id","order"]).d2
    diffs=[abs(r.d2-prior.loc[r.id[6:],r.order]) for r in fits.itertuples() if r.id.startswith("audit_")]
    assert len(diffs)==16 and max(diffs)<1e-5
    p=table("windows_theta")
    old=[pd.read_csv(R.parents[1]/f) for f in ["spatial_length/results/space_fits.csv","rem_substates/results/phase_fits.csv"]]
    f=pd.concat([fits]+old)
    ix=["asset","area","kind","signal","history","order"]
    t=p.merge(f[f.id.isin(p.id)],on="id").query("signal!='synthetic'").pivot(index=ix,columns="seconds",values="d2")
    d=table("criticality").set_index(ix)
    assert len(t)==len(d)==936 and np.allclose(t[2]-t[5],d.loc[t.index,"W"])
    x=table("order_dates").dropna(subset=["embedding"])
    assert np.allclose(x.gap,x.embedding+x.additional) and len(x)==76
    assert len(table("synthetic"))==26
    print(len(fits),"new fits, anchors, orders and additive decomposition checked")


def predictions():
    d=table("forecasts")
    ix=["area","signal","history","order","target"]
    assert (d.first_date<d.date).all() and np.allclose(abs(d.actual-d.prediction),d.mae)
    assert (d.groupby(ix+["method"]).size()==12).all()
    assert not d.duplicated(ix+["method","animal","date"]).any()
    err=d.groupby(ix+["method","animal"]).mae.mean().groupby(level=ix+["method"]).mean().unstack()
    scores=table("mae").set_index(ix).loc[err.index]
    assert np.allclose(err,scores[err.columns])
    assert np.allclose(scores.gain,scores.observed-scores.equal)
    raw=d.query("target=='original'").groupby(["area","order","animal","date"]).actual
    assert (raw.nunique()==1).all()
    # Check that the first-date features come from the intended source and model.
    v=table("criticality")
    for area in ("DG","CA3"):
        for signal in ("raw","residual","peak","sham"):
            for order in (5,10):
                cond="area==@area and signal==@signal and order==@order and history=='measured'"
                a=v.query(cond).groupby(["animal","date","kind"]).W.mean().unstack()
                first=a.groupby("animal").head(1)
                y=a.drop(first.index).observed.groupby("animal").mean()
                sub=d.query(cond+" and target=='same' and method=='equal'")
                x=first.droplevel("date").equal
                for animal,g in sub.groupby("animal"):
                    others=y.drop(animal)
                    b=np.clip(np.polyfit(x.loc[others.index],others,1)[0],0,1)
                    assert np.allclose(g.prediction,others.mean()+b*(x[animal]-x.loc[others.index].mean()))
    print("Date separation, fixed raw targets, six-mouse training and animal-weighted MAE checked")


if __name__=="__main__":
    inputs()
    results()
    predictions()
