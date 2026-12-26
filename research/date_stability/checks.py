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
    w=table("windows")
    assert w.asset.nunique()==38 and w.animal.nunique()==7
    assert len(w.drop_duplicates(["animal","date"]))==36 and not w.silent.any()
    sizes=w.groupby("group").blocks
    for group,blocks in dict(EA=15,EB=15,LA=15,LB=15,short=6,long=30).items():
        assert set(sizes.get_group(group))=={blocks}
    assert set(w[w["mode"]=="five"].m)=={5}
    assert len(set(w.id)-{q["id"] for q in read("repeat")})<=348
    print("Source hashes, calendar groups and durations checked")


def results():
    rc=read("repeat_receipt")
    assert rc["input_sha256"]==sha256((R/"repeat.json").read_bytes()).hexdigest()
    assert "R2024b" in rc["matlab"] and rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507"
    fits=table("repeat_fits")
    assert rc["valid"]==rc["fits"]==len(fits)==2*len(read("repeat")) and fits.valid.all()
    prior=pd.read_csv(R.parents[1]/"three_model/results/triad_fits.csv").set_index(["id","order"]).d2
    diffs=[abs(r.d2-prior.loc[r.id[6:],r.order]) for r in fits.itertuples() if r.id.startswith("audit_")]
    assert len(diffs)==16 and max(diffs)<1e-5
    w=table("windows")
    d=table("effects")
    old=pd.read_csv(R.parents[1]/"spatial_length/results/space_fits.csv")
    ix=["asset","area","state","group","mode"]
    for p in (5,10):
        f=pd.concat([fits,old]).query("order==@p")
        f=f[f.id.isin(w.id)].set_index("id").d2
        t=w.assign(d2=w.id.map(f)).pivot(index=ix,columns="seconds",values="d2")
        v=d[d.order==p].set_index(ix).loc[t.index]
        assert np.allclose(t[2]-t[5],v.late) and np.allclose(t[2]-t[20],v.total)
    u=table("stability").query("panel=='four'")
    assert np.allclose(u.within,u.sampling+u.epoch+u.date_residual)
    print(len(fits),"fits, anchors, effects and variance identities checked")


def held_out():
    d=table("effects")
    a=table("predicted")
    ix=["area","order","mode","endpoint","target","minutes"]
    primary=a.query("area=='DG' and order==5 and mode=='regular' and endpoint=='late' and minutes==5")
    first=d.sort_values(["animal","date","session"]).drop_duplicates("animal").set_index("animal")
    f=d[d.asset.isin(first.asset)].query("area=='DG' and order==5 and mode=='regular' and group=='EA'")
    x=f.set_index("animal").late
    for target in ("NREM","REM","brief"):
        q=primary[primary.target==target]
        assert q.animal.nunique()==7 and (q.date>q.animal.map(first.date)).all()
        assert np.allclose(q.calibration,q.animal.map(x))
        y=q.groupby("animal").y.mean()
        for animal,t in q.groupby("animal"):
            train=y.drop(animal)
            slope=np.clip(np.polyfit(x.loc[train.index],train,1)[0],0,1)
            assert np.allclose(t.beta,slope) and np.allclose(t.baseline,train.mean())
            assert np.allclose(t.learned,train.mean()+slope*(x[animal]-x.loc[train.index].mean()))
    assert not a.duplicated(ix+["animal","date"]).any()
    scores=table("scores").set_index(ix+["model"])
    for model in ["baseline","half","full","learned"]:
        err=abs(a[model]-a.y).groupby([a[k] for k in ix+["animal"]]).mean()
        mae=err.groupby(level=ix).mean()
        assert np.allclose(mae,scores.xs(model,level="model").loc[mae.index,"mae"])
    print("Chronology, training-only calibration, equal mouse weights and MAE checked")


def exploratory():
    a=table("paired_transfer")
    keys=["order","mode","source","target"]
    assert len(a)==252 and (a.groupby(keys).dates.sum()==12).all()
    assert (a.groupby(keys).animal.nunique()==7).all()
    assert (a.groupby(["order","mode","target","animal"]).baseline.nunique()==1).all()
    v=table("drift")
    assert np.allclose(v.yy-2*v.xy*v.slope+v.xx*v.slope**2,v.mse)
    assert len(table("influence").drop_duplicates(["drop1","drop2"]))==21
    print("Paired holdout counts, common baseline and influence checks passed")


if __name__=="__main__":
    inputs()
    results()
    held_out()
    exploratory()
