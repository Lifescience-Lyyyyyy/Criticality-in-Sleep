"""Compare DG forecasts on identical recordings, unit counts and orders."""
import json
import numpy as np
import pandas as pd
import score

NEW=["fastonly","stationary","halves","shifted"]
MODELS=["gain","population","combined"]+NEW+["mean_train"]


def join():
    d=pd.read_csv("forecast_dg.csv")
    obs=pd.read_csv("predictions.csv")
    fits=pd.read_csv("hetero_fits.csv")
    assert fits.valid.all() and len(fits)==2*len(json.load(open("hetero.json")))
    keys=["asset","animal","day","state","area","m","blocks","seconds"]
    out=[]
    for p in (5,10):
        f=fits[fits.order==p].set_index("id").d2
        old=obs[obs.order==p]
        t=d[keys+NEW].merge(old[keys+["order","sample","clean","gain","combined","population","mean_train"]],
                            on=keys,validate="1:1")
        for k in NEW:
            t[k]=f.reindex(t[k]).values
            ca=t.area=="CA3"
            assert t.loc[ca,k].isna().all()
            t.loc[ca,k]=t.loc[ca,"combined"]
        assert len(t)==348 and t.notna().all().all()
        out.append(t)
    return pd.concat(out,ignore_index=True)


if __name__=="__main__":
    data=join()
    data.to_csv("distance.csv",index=False)
    index=["sample","order","animal"]
    abs_error=data[MODELS].sub(data.clean,axis=0).abs()
    pd.concat([data[index+["area","state"]],abs_error],axis=1).groupby(index+["area","state"]).mean().to_csv("absolute.csv")
    score.MODELS=MODELS
    e=score.endpoints(data)
    f=e.groupby(index+["part","term"])[["clean"]+MODELS].mean()
    f.to_csv("animals.csv")
    assert np.allclose(f.xs("early",level="part")+f.xs("late",level="part"),f.xs("total",level="part"))
    cols=["sample","order","term","part"]
    rows=[]
    for key,t in f.groupby(cols):
        for name in MODELS:
            err=abs(t[name]-t.clean)
            delta=err-abs(t.combined-t.clean)
            omit=(delta.sum()-delta)/(len(t)-1)
            rows.append(dict(zip(cols,key),n=len(t),observed=t.clean.mean(),prediction=t[name].mean(),
                         model=name,mae=err.mean(),bias=(t[name]-t.clean).mean(),delta=delta.mean(),
                         wins=sum(delta<0),omit_min=omit.min(),omit_max=omit.max()))
    r=pd.DataFrame(rows)
    r.to_csv("errors.csv",index=False)
    q=r.query("sample=='paired' and order==5 and term in ['DG_NREM','G']")
    print(q.pivot(index=["term","part"],columns="model",values="mae").round(7).to_string())
