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
    p=table("components")
    assert len(p)==28 and all(r.test not in r.training.split("|") and len(set(r.training.split("|")))==6
                              for r in p.itertuples())
    assert p[["rho_fast","rho_slow","fast_only"]].apply(lambda x:x.between(0,1)).all().all()
    assert len(table("memory"))==936
    sh=table("sharing")
    assert len(sh[sh.cut!="across"])==1170 and sh.asset.nunique()==38
    assert np.allclose(sh.aligned-sh.shifted,sh.net)
    for name,count in [("sharing",2),("memory",4)]:
        d=table(name+"_summary").dropna(subset=["holm"]).sort_values("p_flip")
        assert len(d)==count and (d.n==7).all()
        adj=np.minimum(1,np.maximum.accumulate(d.p_flip.to_numpy()*np.arange(count,0,-1)))
        assert np.allclose(adj,d.holm)
    t=table("spectral_summary")
    prior=pd.read_csv(R.parents[1]/"lag_decay/results/spectral_rmse.csv").query("band=='target'")
    index=["sample","state"]
    assert np.allclose(prior[prior.model=="lag"].set_index(index).sort_index().cross,
        t.query("model=='lag' and band=='bridge'").set_index(index).sort_index().cross)
    s=table("plan")
    assert len(s)==348 and (s.sharing==s.lag).all()
    print("Verified inputs, folds, Holm families and previous spectral forecasts")


def results():
    rc=read("fast_receipt")
    assert rc["input_sha256"]==sha256((R/"fast.json").read_bytes()).hexdigest()
    assert "R2024b" in rc["matlab"] and rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507"
    fits=table("fast_fits")
    assert rc["valid"]==rc["fits"]==len(fits)==2068 and fits.valid.all()
    old=pd.read_csv(R.parents[1]/"three_model/results/triad_fits.csv").set_index(["id","order"]).d2
    errors=[abs(r.d2-old.loc[r.id[6:],r.order]) for r in fits.itertuples() if r.id.startswith("audit_")]
    assert len(errors)==16 and max(errors)<1e-5
    d=table("predictions")
    assert len(d)==696 and (d.sharing==d.lag).all()
    plan=table("plan")
    by=["asset","area","state","seconds"]
    for p in (5,10):
        s=d[d.order==p].set_index(by).loc[plan.set_index(by).index]
        f=fits[fits.order==p].set_index("id").d2
        for m in ("population","residual","combined"):
            assert np.allclose(f.loc[plan[m]],s[m],atol=1e-10,rtol=0)
    y=table("animals").set_index(["sample","order","animal","term","part"])
    assert np.allclose(y.xs("early",level="part")+y.xs("late",level="part"),y.xs("total",level="part"))
    for r in table("errors").itertuples():
        g=y.xs((r.sample,r.order,r.term,r.part),level=("sample","order","term","part"))
        assert len(g)==r.n and np.isclose(abs(g[r.model]-g.clean).mean(),r.mae,atol=1e-10)
    keys=["sample","state","band"]
    q=table("rhythm_summary").set_index(keys)
    u=table("spectral_summary").query("model=='combined'").set_index(keys)
    assert len(q)==9 and np.allclose(q.rmse_old,u.loc[q.index,"cross"])
    a=table("correlation_summary").set_index(keys)
    reference=table("sharing_summary").query("cut=='clean'").set_index(keys)
    assert len(a)==9 and np.allclose(a.observed,reference.loc[a.index,"aligned"])
    print("Verified 2,068 fits, 16 anchors, individual distances, errors and rhythm controls")


if __name__=="__main__":
    inputs()
    results()
