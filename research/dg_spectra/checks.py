"""Audit coverage, spectra, frozen forecasts and final statistics using only the published tables."""
from pathlib import Path
from hashlib import sha256
from itertools import product
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
R=Path(__file__).resolve().parent/"results"
OLD=R.parents[1]/"dg_decoupling"/"results"
KEY=["group","animal","date"]


def read(p):
    return json.loads(p.read_text())


def tab(k):
    return pd.read_csv(R/(k+".csv"))


def coverage():
    for path,digest in read(R/"inputs.json").items():
        assert sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    prev=read(OLD/"fresh.json")+read(OLD.parents[1]/"dg_transfer/results/verified_transfer.json")
    prior=[q for q in prev if q["reason"]=="pass"]
    rows=read(R/"cohort.json")
    assert len(rows)==len({q["asset"] for q in rows})
    keep=[q for q in rows if q["reason"]=="pass"]
    ids={}
    for q in keep:
        assert len(q["unit"])>=6 and len(set(q["shank"]))>=(1 if q["group"]=="single" else 2)
        t=np.array(q["times"])
        assert t.shape==(2,40)
        same=[p for p in prior if p["asset"]==q["asset"]]
        assert q["extra"]==(not same)
        for p in same:
            t=np.r_[t.ravel(),np.ravel(p["times"])]
            assert q["sha256"]==p["sha256"] and q["group"]==p["group"]
            if "unit" in p:assert q["unit"]==p["unit"] and q["shank"]==p["shank"]
        assert np.diff(np.sort(t.ravel())).min()>=20-1e-7
        ids.setdefault(q["group"],set()).add(q["animal"])
    assert len(set.union(*ids.values()))==sum(map(len,ids.values()))
    assert min(len(ids[g]) for g in ("train","test"))>=5
    print(pd.DataFrame(keep).groupby("group").agg(mice=("animal","nunique"),sessions=("asset","size"),extra=("extra","sum")))
    print("Excluded",[(r["animal"],r["date"],r["reason"]) for r in rows if r["reason"]!="pass"])
    return keep


def forecasts(keep):
    v=tab("design")
    assert set(v.asset)=={q["asset"] for q in keep}
    for asset,q in v.groupby("asset"):
        expected={"WWW","NNN"} if q.group.iloc[0]=="single" else {"".join(k) for k in product("WN",repeat=3)}
        z=q.groupby(["mix","seconds"]).size()
        assert set(q.mix)==expected and set(q.seconds)=={2,5} and len(z)==2*len(expected) and (z==2).all()
    raw=read(R/"spectra.json")
    assert len(raw)==len(v)+8 and [q["id"] for q in raw[:-8]]==list(v.id)
    d=tab("diagnostics").query("group!='single'")
    for band in ("slow","fast","upper"):
        assert d[band+"_kept"].between(0,1).all() and d[band+"_null"].between(0,1).all()
    # Replay the previous one-predictor weighted ridge using covariance / variance.
    s=pd.read_csv(OLD/"observations.csv").query("group=='train'").groupby(["animal","date","state"]).early_tilt.mean().unstack()
    x=s.NREM-s.WAKE
    w=1/x.groupby(level=0).transform("size")
    w/=w.sum()
    xm=w@x
    l=tab("locked")
    e=tab("early").query("group!='train'").groupby(KEY+["state"]).tilt.mean().unstack()
    assert set(l.animal).isdisjoint(s.index.get_level_values(0))
    y=pd.read_csv(OLD/"effects.csv").query("group=='train'")
    for (p,m),a in y.groupby(["order","metric"]):
        target=a.set_index(["animal","date"]).loc[x.index,"actual"]
        ym=w@target
        beta=((w*(x-xm))@(target-ym))/(1.1*(w@((x-xm)**2)))
        u=l[(l.order==p)&(l.metric==m)].pivot(index=KEY,columns="model",values="forecast")
        assert u.index.equals(e.index)
        assert np.allclose(u["mean"],ym) and np.allclose(u.ratio,ym+beta*(e.NREM-e.WAKE-xm))
    print("Reconstructed",len(l),"frozen values from the previous training subset")
    return len(raw)


def results(n):
    rc=read(R/"spectra_receipt.json")
    assert rc["input_sha256"]==sha256((R/"spectra.json").read_bytes()).hexdigest()
    assert rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507" and "R2024b" in rc["matlab"]
    f=tab("spectra_fits")
    assert f.valid.all() and len(f)==rc["valid"]==rc["fits"]==2*n
    prior=pd.read_csv(OLD/"decouple_fits.csv").set_index(["id","order"]).d2
    anchors=[abs(r.d2-prior.loc[r.id[6:],r.order]) for r in f.itertuples() if r.id.startswith("check_")]
    assert len(anchors)==16 and max(anchors)<1e-5
    u=tab("design").merge(f[f.order>=10],on="id",validate="many_to_many")
    assert len(u)==(n-8)*3//2
    v=u.groupby([*KEY,"mix","seconds"]).d2.mean().unstack()
    v["distance"],v["W"]=v[5],v[2]-v[5]
    a=tab("attribution").query("order=='high'")
    assert np.allclose(a.rate+a.residual+a.shared,a.observed)
    locked=tab("locked").query("order=='high'")
    for metric in ("distance","W"):
        q=v[metric].unstack()
        y=q.NNN-q.WWW
        m=a[a.metric==metric].set_index(KEY)
        t=q.loc[m.index]
        assert np.allclose(m.observed,y.loc[m.index])
        # Subset weights for the middle factor, independent of path enumeration.
        assert np.allclose(m.residual,(t.WNW-t.WWW+t.NNN-t.NWN)/3+(t.NNW-t.NWW+t.WNN-t.WWN)/6)
        p=locked[locked.metric==metric].pivot(index=KEY,columns="model",values="forecast")
        err=p.sub(y.loc[p.index],axis=0).abs().groupby(level=["group","animal"]).mean()
        stats=tab("scores").query("order=='high' and model=='ratio' and group!='extra_dates'")
        for b in stats[stats.metric==metric].itertuples():
            z=err.loc[b.group]
            gain=z["mean"]-z.ratio
            assert np.isclose(gain.mean(),b.gain) and np.isclose(z.ratio.mean(),b.mae) and sum(gain>0)==b.better
    print(len(f),"valid fits,",len(anchors),"anchors, high-order attribution and forecast scores checked")


if __name__=="__main__":
    data=coverage()
    if "--cohort" not in sys.argv:
        n=forecasts(data)
        if "--before" not in sys.argv:results(n)
