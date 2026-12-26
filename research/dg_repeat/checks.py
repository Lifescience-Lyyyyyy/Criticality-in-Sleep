"""Small-table replication of isolation, forecast and contribution checks."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
R=Path(__file__).resolve().parent/"results"
V=ROOT/"research/dg_spectra/results"
ID=["order","metric","animal"]


def js(p):
    return json.loads(p.read_bytes())


def tab(k):
    return pd.read_csv(R/(k+".csv"))


def inputs():
    for name,h in js(R/"inputs.json").items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    old={}
    for src in ("dg_transfer/results/verified_transfer","dg_decoupling/results/fresh","dg_spectra/results/cohort"):
        for q in js(ROOT/"research"/(src+".json")):
            if q["reason"]=="pass" and q["group"]=="test":
                old.setdefault(q["asset"],[]).append(q)
    new=js(R/"replicate.json")
    assert len(new)==len({q["asset"] for q in new})==25
    for q in new:
        v=old[q["asset"]]
        for k in ("animal","date","sha256","unit","shank"):
            assert q[k]==v[-1][k]
        assert len(q["unit"])>=6 and len(set(q["shank"]))>=2
        assert np.shape(q["times"])==(2,20)
        t=np.concatenate([np.ravel(p["times"]) for p in v+[q]])
        assert np.diff(np.sort(t)).min()>=20-1e-7
    a=pd.DataFrame(new)
    assert len(a.groupby(["animal","date"]))==24 and a.animal.nunique()==7
    print("25 test recordings, 24 dates, seven mice. No overlapping blocks.")


def locked():
    a=pd.read_csv(V/"attribution.csv").sort_values(["animal","date"])
    b=tab("frozen")
    assert len(b)==70 and not b.duplicated(ID).any()
    for (p,k),v in a.groupby(["order","metric"]):
        t=v.query("group=='train'")
        y=v.query("group=='test'").groupby("animal").first()
        f=b[(b.order==p)&(b.metric==k)].set_index("animal").sort_index()
        assert not set(y.index)&set(t.animal)
        assert f.initial_date.equals(y.date)
        for term,col in [("residual","D"),("shared","H"),("observed","direct")]:
            x=t.groupby("animal")[term].first()
            z=t[t.duplicated("animal")].groupby("animal")[term].mean()
            slope=np.clip(np.polyfit(x,z,1)[0],0,1)
            assert np.allclose(f[col]-f["mean"],slope*(y[term]-x.mean()))
        assert np.allclose(f.dual,f.D+f.H-f["mean"])
        assert np.allclose(f["mean"],t[t.duplicated("animal")].groupby("animal")["observed"].mean().mean())
    u=tab("frozen").merge(tab("signed"),on=ID+["initial_date"],validate="one_to_one")
    assert len(u)==70 and np.allclose(u.signed,u.signed_D+u.signed_H+u.rate_mean)
    design=tab("layout")
    assert len(design)==800 and design.groupby(["asset","mix","seconds"]).size().eq(2).all()
    raw=js(R/"retest.json")
    assert len(raw)==808 and [q["id"] for q in raw[:-8]]==list(design.id)
    assert tab("markers").shape[0]==100
    print("Reproduced frozen coefficients and predictions for 70 mouse/endpoint/order rows.")


def final():
    rc=js(R/"retest_receipt.json")
    assert rc["input_sha256"]==sha256((R/"retest.json").read_bytes()).hexdigest()
    assert rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507" and "R2024b" in rc["matlab"]
    f=tab("retest_fits")
    assert f.valid.all() and len(f)==rc["valid"]==rc["fits"]==1616
    old=pd.read_csv(V/"spectra_fits.csv").set_index(["id","order"]).d2
    diff=[abs(row.d2-old.loc[row.id[6:],row.order]) for row in f.itertuples() if row.id.startswith("check_")]
    assert len(diff)==16 and max(diff)<1e-5
    q=tab("layout").merge(f[f.order>=10],on="id")
    assert len(q)==1200
    m=q.groupby(["animal","date","mix","seconds"]).d2.mean().unstack()
    m["W"],m["distance"]=m[2]-m[5],m[5]
    s=tab("scores").query("order=='high' and sample=='B'")
    for k in ("W","distance"):
        c=tab("components").query("order=='high' and metric==@k").set_index(["animal","date"]).sort_index()
        t=m[k].unstack().loc[c.index]
        assert np.allclose(c.residual,(t.WNW-t.WWW+t.NNN-t.NWN)/3+(t.NNW-t.NWW+t.WNN-t.WWN)/6)
        assert np.allclose(c.shared,(t.WWN-t.WWW+t.NNN-t.NNW)/3+(t.NWN-t.NWW+t.WNN-t.WNW)/6)
        assert np.allclose(c.observed,c.residual+c.rate+c.shared) and np.allclose(c.observed,t.NNN-t.WWW)
        u=c.reset_index().merge(tab("frozen"),on=ID).merge(tab("signed"),on=ID+["initial_date"])
        z=u[u.date>u.initial_date]
        assert len(z)==17 and z.animal.nunique()==7
        for row in s[s.metric==k].itertuples():
            e=(z[row.model]-z.observed).abs().groupby(z.animal).mean()
            assert np.isclose(e.mean(),row.mae)
        gross=z.residual.abs()+z.shared.abs()
        frac=1-(z.residual+z.shared).abs().groupby(z.animal).mean().mean()/gross.groupby(z.animal).mean().mean()
        r=tab("cancellation").query("order=='high' and sample=='B' and metric==@k").iloc[0]
        assert np.isclose(frac,r.fraction) and np.isclose(r.sum_variance,r.separate_variance+r.cross_term)
    a=tab("identity")
    for row in tab("repeatability").itertuples():
        z=a[(a.metric==row.metric)&(a.term==row.term)&(a.order==row.order)]
        assert len(z)==7 and np.isclose(z["first"].corr(z.future),row.r)
        assert np.isclose(z.first_mae.mean(),row.first_mae) and np.isclose(z.random_mae.mean(),row.random_mae)
    assert sha256((V/"design.csv").read_bytes()).hexdigest()=="5354c8c80f30f2d23d77ca314a79de447dc6aeab011e2d979fa4ae95174ed3fc"
    assert len(tab("date_losses"))==70 and len(tab("paths"))==14
    for k in ("W","distance"):
        path=tab("paths").query("metric==@k and path=='mean'").iloc[0]
        r=tab("cancellation").query("metric==@k and sample=='B' and order=='high'").iloc[0]
        assert np.isclose(path.cross,r.across_opposite) and np.isclose(path.B,r.cross_term)
    losses=tab("date_losses").groupby(["metric","term"])[["aligned","other"]].mean()
    ctrl=tab("date_control").set_index(["metric","term"])
    assert np.allclose(losses,ctrl.loc[losses.index,["aligned","other"]])
    print("1,616 valid fits, 16 anchors. High-order contributions, 17-date MAE and cancellation verified.")


if __name__=="__main__":
    inputs()
    if "--inputs" not in sys.argv:
        locked()
        if "--before" not in sys.argv:final()
