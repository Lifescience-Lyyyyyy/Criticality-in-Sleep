"""Forecast with training animals only and separate two spectral contributions."""
import numpy as np
import pandas as pd
from scorestate import predict
from scorelag import flips

KEY=["group","animal","date"]
Y=["distance","W"]
MODELS={"mean":[],"sync":["early_sync"],"time":["early_memory"],
        "joint":["early_sync","early_memory"],"tilt":["early_tilt"],"slow":["early_slow"],
        "slow_time":["early_slow","early_memory"],"within":["early_inner","early_local"],
        "previous":["early_slow","early_own"],
        "own":["early_own"],"sync_own":["early_sync","early_own"]}


def features():
    allx=pd.read_csv("observations.csv")
    raw=allx.groupby(["state",*KEY])[["early_sync","early_memory","early_slow","early_tilt","early_inner","early_local","early_own"]].mean()
    x=raw.loc["NREM"]-raw.loc["WAKE"]
    x["state"]="change"
    return x


def targets():
    fits=pd.read_csv('decouple_fits.csv')
    assert fits.valid.all()
    full=pd.read_csv("mixes.csv").merge(fits[["id","order","d2"]],on="id",validate="one_to_many")
    index=["order",*KEY,"mix"]
    t=full.groupby(index+["seconds"]).d2.mean().unstack()
    t["distance"]=t[5]
    t["W"]=t[2]-t[5]
    t=t[Y].reset_index()
    h=t[t.order>=10].groupby(index[1:])[Y].mean().reset_index()
    h["order"]="high"
    u=pd.concat([t,h]).set_index(index)[Y].unstack()
    frames=[]
    for metric in Y:
        q=u[metric].copy()
        q["actual"]=q.NN-q.WW
        q["self_effect"]=((q.NW-q.WW)+(q.NN-q.WN))/2
        q["gain_effect"]=((q.WN-q.WW)+(q.NN-q.NW))/2
        q["interaction"]=q.NN-q.NW-q.WN+q.WW
        q["metric"]=metric
        assert np.allclose(q.self_effect+q.gain_effect,q.actual)
        frames.append(q)
    a=pd.concat(frames).reset_index()
    a.to_csv("effects.csv",index=False)
    z=a.groupby(["order","metric","group","animal"]).mean(numeric_only=True)
    rows=[]
    for (o,k,g),q in z.groupby(level=["order","metric","group"]):
        for term in ["actual","self_effect","gain_effect","interaction"]:
            d=q[term]
            rows.append(dict(order=o,metric=k,group=g,term=term,n=len(d),mean=d.mean(),positive=sum(d>0),
                             agrees=sum(d*q.actual>0),p=flips(d) if len(d)>1 else np.nan,mae=(q.actual-d).abs().mean()))
    table=pd.DataFrame(rows)
    table.to_csv("effects_summary.csv",index=False)
    print(table.query("order=='high'").round(5).to_string(index=False))
    return a.pivot(index=index[:-1],columns="metric",values="actual")


def score():
    x=features()
    target=targets()
    rows=[]
    for order,v in target.groupby(level="order",sort=False):
        t=x.join(v.droplevel("order"),validate="one_to_one").reset_index()
        assert t.notna().all().all()
        train=t[t.group=="train"]
        test=t[t.group!="train"]
        assert len(train.animal.unique())>=5 and not set(train.animal)&set(test.animal)
        for tag,cols in MODELS.items():
            p=predict(train,test,cols,Y)
            for i,k in enumerate(Y):
                a=test[KEY+list(x.columns[:-1])].copy()
                a["order"],a["metric"],a["model"]=order,k,tag
                a["actual"],a["forecast"]=test[k],p[:,i]
                a["error"]=abs(a.actual-a.forecast)
                rows.append(a)
    v=pd.concat(rows)
    v.to_csv("predictions.csv",index=False)
    t=v.groupby(["order","group","metric","animal","model"]).error.mean().unstack()
    t.to_csv("mouse_errors.csv")
    stats=[]
    for (o,g,k),q in t.groupby(level=["order","group","metric"]):
        for col in q:
            u=q["mean"]-q[col]
            d=(u.sum()-u)/(len(u)-1) if len(u)>1 else u
            stats.append(dict(order=o,group=g,metric=k,model=col,n=len(q),mae=q[col].mean(),
                    better=sum(u>0),gain=u.mean(),p=flips(u) if len(u)>1 else np.nan,low=d.min(),high=d.max()))
    z=pd.DataFrame(stats)
    z.to_csv("scores.csv",index=False)
    print(z.query("order=='high'").round(5).to_string(index=False))


if __name__=="__main__":
    score()
