"""Reproduce fitted contrasts and the source-only transfer using just released tables."""
from pathlib import Path
from hashlib import sha256
import json
import pandas as pd
import numpy as np

R=Path(__file__).resolve().parent/'results'
OLD=R.parents[1]/"dg_states"/"results"


def csv(name):
    return pd.read_csv(R/(name+".csv"))


def read(name):
    return json.loads((R/(name+'.json')).read_text())


def inputs():
    for f,h in read('inputs').items():
        assert sha256((R.parents[2]/f).read_bytes()).hexdigest()==h,f
    sessions=[r for r in read('verified_transfer') if r['reason']=='pass']
    ids={k:{r["animal"] for r in sessions if r["group"]==k} for k in ("train","test","external")}
    assert len(ids["train"])==7 and len(ids["test"])>=5 and not ids["train"]&ids["test"]
    for r in sessions:
        a=np.array(r["times"])
        assert a.shape==(2,r["blocks"]) and np.diff(np.sort(a.ravel())).min()>=20-1e-7
        if r["group"]=="test":
            assert 12<=r["blocks"]<=32 and len(set(r["shank"]))>=2 and len(r["shank"])>=6
    c=csv('components')
    assert len(c)==2*len(sessions) and np.allclose(c.original,c['first']+c.second+c.remaining)
    i=['asset','state']
    t=c[c.group=="train"].set_index(i)
    src=pd.read_csv(OLD/'states.csv').query("area=='DG'").set_index(i)
    assert np.allclose(t.full,src.loc[t.index].marker,rtol=0,atol=1e-10)
    assert np.allclose(t.late,src.loc[t.index].both,rtol=0,atol=1e-10)
    q=csv('history_sessions')
    assert len(q)==len(c) and np.allclose(q.total,q.own+q.shared+q.peer)
    assert np.allclose(q.aligned,q.peer-q['shift'])
    rec=read('transfer_receipt')
    assert rec['input_sha256']==sha256((R/"transfer.json").read_bytes()).hexdigest()
    assert "R2024b" in rec["matlab"] and rec["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507"
    f=csv('transfer_fits')
    assert f.valid.all() and rec["fits"]==rec["valid"]==len(f)==2*len(read("transfer"))
    old=pd.read_csv(OLD/"states_fits.csv").set_index(["id","order"]).d2
    error=[abs(v.d2-old.loc[v.id[6:],v.order]) for v in f.itertuples() if v.id.startswith("check_")]
    assert len(error)==16 and max(error)<1.e-5
    print('Checked input hashes, disjoint mice, historical replay, components and',len(f),'fits')
    return f


def forecast(f):
    key=['group','state','animal','date']
    q=csv("design").merge(f.query("order>=10"),on="id")
    assert len(q)==3*len(csv("design"))//2
    a=q.groupby(key+["seconds"]).d2.mean().unstack()
    x=csv("components").groupby(key).marker.mean()
    a["marker"]=x.loc[a.index]
    a["distance"],a["W"]=a[5],a[2]-a[5]
    def diff(group):
        return a.loc[group].loc['NREM']-a.loc[group].loc['WAKE']
    u,v=diff("train"),diff("test")
    weights=1/u.groupby(level="animal").marker.transform("size")
    w=weights/weights.sum()
    x0=w@u.marker
    y=csv("dates").query("order=='high' and model=='reduced'")
    scores=csv("transfer_scores").query("order=='high' and model=='reduced'").set_index("metric")
    for k in ("W","distance"):
        mean=w@u[k]
        slope=(w*(u.marker-x0))@(u[k]-mean)/(1.1*(w@(u.marker-x0)**2))
        pred=mean+slope*(v.marker-x0)
        s=y[y.metric==k].set_index(["animal","date"]).loc[v.index]
        assert np.allclose(pred,s.forecast) and np.allclose(s.value,v[k]) and np.allclose(s.null,mean)
        gain=((v[k]-mean).abs()-(v[k]-pred).abs()).groupby(level="animal").mean()
        assert np.isclose(gain.mean(),scores.loc[k,"gain"]) and (gain>0).sum()==scores.loc[k,"positive"]
        print(k,len(v),"new dates",len(gain),"mice, verified predictions and gains")


if __name__=="__main__":
    forecast(inputs())
