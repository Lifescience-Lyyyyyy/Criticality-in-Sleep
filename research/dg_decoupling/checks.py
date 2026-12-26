"""Verify published summaries locally. No remote arrays or fitting toolkit required."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
R=Path(__file__).resolve().parent/"results"
OLD=R.parents[1]/"dg_transfer"/"results"
KEY=["group","animal","date"]


def read(k):
    return json.loads((R/(k+".json")).read_text())


def tab(k):
    return pd.read_csv(R/(k+".csv"))


def audit():
    for f,h in read("inputs").items():
        assert sha256((ROOT/f).read_bytes()).hexdigest()==h,f
    prior={r["asset"]:r for r in json.loads((OLD/"verified_transfer.json").read_text())}
    v=[r for r in read("fresh") if r["reason"]=="pass"]
    group={}
    for r in v:
        t=np.array(r["times"])
        assert 24<=r["blocks"]<=40 and t.shape==(2,r["blocks"])
        if r["group"]!="challenge":
            old=prior[r["asset"]]
            assert r["unit"]==old["units"]["DG"] and r["shank"]==old["shank"]
            assert old["group"]==r["group"] and r["sha256"]==old["sha256"]
            t=np.r_[t.ravel(),np.ravel(old["times"])]
        assert np.diff(np.sort(t.ravel())).min()>=20-1e-7
        group.setdefault(r["group"],set()).add(r["animal"])
    assert len(set.union(*group.values()))==sum(map(len,group.values()))
    assert min(len(group[g]) for g in ("train","test"))>=5
    a=tab("observations")
    assert len(a)==len(v)*2 and set(a.asset)=={r["asset"] for r in v}
    assert np.allclose(a.memory,a.weight*a.plus+(1-a.weight)*a.minus)
    assert np.allclose(a.sync,a.s_baseline+a.s_within)
    assert np.allclose(a.baseline+a.within+a.edge,a.memory)
    p=tab("persistence")
    assert len(p)==len(v) and np.allclose(p.memory,p.mix+p.sum_persistence+p.difference_persistence)
    control=tab("surrogate").pivot(index=["asset","state"],columns="model",values="sync")
    assert np.allclose(control.observed,control.shuffle_time)
    past=tab("past_sessions").set_index(["asset","state"])
    original=a.set_index(["asset","state"]).loc[past.index]
    assert len(past)==len(a) and past.index.is_unique
    assert np.allclose(past.full,original.own_r2) and np.allclose(past.c0,original.s_center)
    assert np.allclose(past.between+past.within,past.full)
    assert np.allclose(past.earlier+past.added,past.full_prior)
    rc=read("decouple_receipt")
    assert rc["input_sha256"]==sha256((R/"decouple.json").read_bytes()).hexdigest()
    assert rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507" and "R2024b" in rc["matlab"]
    f=tab("decouple_fits")
    assert f.valid.all() and rc["fits"]==rc["valid"]==len(f)==32*len(v)+16
    old=pd.read_csv(OLD/"transfer_fits.csv").set_index(["id","order"]).d2
    e=[abs(r.d2-old.loc[r.id[6:],r.order]) for r in f.itertuples() if r.id.startswith("check_")]
    assert len(e)==16 and max(e)<1e-5
    print(len(v),"files, previous blocks excluded, animal IDs and time controls checked")
    print(len(f),"valid fits, 16 anchors and all decomposition identities checked")
    return a,f


def predictions(a,f):
    k=["early_sync","early_memory"]
    v=a.groupby(["state",*KEY])[k].mean()
    x=v.loc["NREM"]-v.loc["WAKE"]
    q=tab("mixes").merge(f[f.order>=10],on="id")
    assert len(q)==len(a)*12
    m=q.groupby(["mix",*KEY,"seconds"]).d2.mean().unstack()
    m["distance"],m["W"]=m[5],m[2]-m[5]
    t=x.join((m.loc["NN"]-m.loc["WW"])[["distance","W"]])
    effects=tab("effects")
    assert np.allclose(effects.self_effect+effects.gain_effect,effects.actual)
    for metric in ["distance","W"]:
        z=effects[(effects.order=="high")&(effects.metric==metric)].set_index(KEY).loc[t.index]
        assert np.allclose(z.actual,t[metric])
        assert np.allclose(z.self_effect,((m.loc["NW"]-m.loc["WW"]+m.loc["NN"]-m.loc["WN"])[metric]/2).loc[t.index])
    # Different solver from scorestate, using weighted augmented least squares.
    train=t.loc["train"]
    test=t.drop(index="train",level="group")
    w=1/train.groupby(level="animal").early_sync.transform("size").to_numpy()
    w=(w/w.sum())[:,None]
    mu=w.T@train[k].values
    scale=np.sqrt(np.sum(w*(train[k].values-mu)**2,axis=0))
    X=np.vstack([np.sqrt(w)*(train[k].values-mu)/scale,np.eye(2)*np.sqrt(.1)])
    forecast=tab("predictions").query("order=='high' and model=='joint'")
    for metric in ["distance","W"]:
        y=train[metric].values
        mean=w[:,0]@y
        b=np.linalg.lstsq(X,np.r_[np.sqrt(w[:,0])*(y-mean),0.,0.],rcond=None)[0]
        pred=mean+(test[k].values-mu)/scale@b
        obs=forecast[forecast.metric==metric].set_index(KEY).loc[test.index]
        assert np.allclose(pred,obs.forecast) and np.allclose(test[metric],obs.actual)
        u=obs.loc["test"]
        change=((u.actual-mean).abs()-(u.actual-u.forecast).abs()).groupby(level="animal").mean()
        v=tab("scores").query("model=='joint' and group=='test' and order=='high'").set_index("metric")
        assert np.isclose(change.mean(),v.loc[metric,"gain"]) and sum(change>0)==v.loc[metric,"better"]
        print(metric,len(test),"held-out dates reproduced from source-only fit")


if __name__=="__main__":
    predictions(*audit())
