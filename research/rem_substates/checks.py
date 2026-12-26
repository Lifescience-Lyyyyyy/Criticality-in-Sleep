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
    v=json.loads((R.parents[1]/"lag_decay/results/verified.json").read_text())
    ref=pd.DataFrame([r for r in v if r["state"]=="REM"]).set_index("asset")
    for col in ["field","DG","CA3"]:
        assert s[col].equals(s.asset.map(ref[col]))
    a=table("occupancy")
    assert len(a)==40 and (a.positive+a.negative==a.blocks).all()
    assert np.allclose(a.phasic_s,a.fraction*a.blocks*18)
    assert (a[a.rule=="first"].groupby("animal").candidate_ms.nunique()==1).all()
    t=table("contrasts")
    for rule,z in t.groupby("rule"):
        assert len(z)==7 and np.allclose(z.holm,np.minimum(1,np.maximum.accumulate(z.p.to_numpy()*np.arange(7,0,-1))))
    print("Sources, event support, per-mouse thresholds and correction verified")


def results():
    rc=read("phase_receipt")
    assert rc["input_sha256"]==sha256((R/"phase.json").read_bytes()).hexdigest()
    assert "R2024b" in rc["matlab"] and rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507"
    fits=table("phase_fits")
    assert rc["valid"]==rc["fits"]==len(fits)==2*len(read("phase")) and fits.valid.all()
    prior=pd.read_csv(R.parents[1]/"three_model/results/triad_fits.csv").set_index(["id","order"]).d2
    diffs=[abs(r.d2-prior.loc[r.id[6:],r.order]) for r in fits.itertuples() if r.id.startswith("audit_")]
    assert len(diffs)==16 and max(diffs)<1e-5
    p=table("profiles")
    old=pd.read_csv(R.parents[1]/"spatial_length/results/space_fits.csv")
    fits=pd.concat([old,fits])
    fits=fits[fits.id.isin(p.id)]
    ix=["asset","order","area","rule","kind"]
    d=p.merge(fits,on="id").pivot(index=ix,columns="seconds",values="d2")
    v=table("distances").set_index(ix)
    assert len(d)==len(v) and np.allclose(d[2]-d[5],v.loc[d.index,"W"])
    q=table("dates").query("area=='DG' and order==5 and rule=='first'")
    assert len(q)==19 and q.equal.isna().sum()==1
    assert set(q[q.equal.isna()].animal)=={"YutaMouse55"}
    hist=pd.read_csv(R.parents[1]/"date_stability/results/paired_stability.csv")
    s=table("stability")
    for order in (5,10):
        old=hist.query("order==@order and mode=='regular' and target=='REM'").icc.iloc[0]
        assert np.allclose(s.query("order==@order and area=='DG' and cohort=='all' and measure=='observed'").icc,old)
    print(len(fits),"used fits including historical curves, anchors, profiles and prior repeatability verified")


def predictions():
    t=table("forecasting")
    assert (t.date>t.initial).all()
    ix=["area","order","rule","method"]
    assert (t.groupby(ix).size()==12).all() and not t.duplicated(ix+["animal","date"]).any()
    err=abs(t.predicted-t.observed)
    assert np.allclose(err,t.error)
    mae=t.groupby(ix+["animal"]).error.mean().groupby(level=ix).mean()
    assert np.allclose(mae,table("errors").set_index(ix).loc[mae.index,"mae"])
    dates=table("dates")
    # Independent reconstruction of all folds for the primary endpoint.
    q=dates.query("area=='DG' and order==5 and rule=='first'")
    y=t.query("area=='DG' and order==5 and rule=='first'")
    for test,g in y.groupby("animal"):
        train=q[q.animal!=test]
        a=train.groupby("animal")
        x=train.fraction-a.fraction.transform("mean")
        z=train.observed-a["observed"].transform("mean")
        b=(x*z).groupby(train.animal).mean().sum()/(x*x).groupby(train.animal).mean().sum()
        start=q[q.cal].set_index("animal")
        for name,j in g.groupby("method"):
            slope=b if name=="conditional" else 0
            col="equal" if name=="balanced" else name if name.startswith("random") else "observed"
            src=start[col]-slope*start.fraction
            target=(train.observed-slope*train.fraction)[~train.cal].groupby(train.animal).mean()
            coef=0 if name=="mean" else np.clip(np.polyfit(src.loc[target.index],target,1)[0],0,1)
            pred=target.mean()+coef*(src[test]-src.loc[target.index].mean())+slope*j.fraction
            assert np.allclose(j.predicted,pred)
    print("Date isolation, equal animal weights, regression and unaltered targets verified")


def supplementary():
    m=table("matched").query("rule=='first'")
    assert m.asset.nunique()==20 and m[m.metric=="DG_Hz"].pairs.sum()==176
    assert np.allclose(m.event-m.control,m["diff"])
    v=table("specific")
    ix=["area","order","rule","target","source"]
    assert (v.groupby(ix).dates.sum().isin([11,12])).all()
    for s,method in [("observed","raw"),("equal","balanced")]:
        t=v[(v.target=="observed")&(v.source==s)].groupby(ix[:3]).mae.mean()
        e=table("errors")
        assert np.allclose(t,e[e.method==method].set_index(ix[:3]).loc[t.index,"mae"])
    print("Matched intervals and source-by-target forecast controls verified")


if __name__=="__main__":
    inputs()
    results()
    predictions()
    supplementary()
