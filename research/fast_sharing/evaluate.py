"""Join audited projections with the locked previous baseline and score each mouse."""
import json
import pandas as pd
import numpy as np
import score

MODELS=["gain","lag","sharing","population","residual","combined","mean_train"]


def join():
    obs=pd.read_csv("distances.csv")
    plan=pd.read_csv("plan.csv")
    assert (plan.sharing==plan.lag).all()
    fits=pd.read_csv("fast_fits.csv")
    assert fits.valid.all() and len(fits)==2*len(json.load(open("fast.json")))
    d=plan
    keys=["asset","animal","day","state","area","m","blocks","seconds"]
    out=[]
    for p in (5,10):
        old=obs[obs.order==p]
        s=fits[fits.order==p].set_index("id").d2
        t=d[keys].copy()
        for k in ["population","residual","combined"]:
            t[k]=s.loc[d[k]].values
        t=t.merge(old[keys+["order","sample","clean","gain","lag","mean_train"]],on=keys,validate="1:1")
        t["sharing"]=t.lag
        assert len(t)==348 and t.notna().all().all()
        out.append(t)
    return pd.concat(out,ignore_index=True)


if __name__=="__main__":
    data=join()
    data.to_csv("predictions.csv",index=False)
    idx=["sample","order","animal"]
    absolute=data[MODELS].sub(data.clean,axis=0).abs()
    absolute=pd.concat([data[idx],absolute],axis=1).groupby(idx).mean()
    absolute.to_csv("absolute.csv")
    print(absolute.groupby(["sample","order"]).mean().round(6).to_string())
    score.MODELS=MODELS
    e=score.endpoints(data)
    f=e.groupby(idx+["part","term"])[["clean"]+MODELS].mean()
    f.to_csv("animals.csv")
    assert np.allclose(f.xs("early",level="part")+f.xs("late",level="part"),f.xs("total",level="part"))
    cols=["sample","order","term","part"]
    rows=[]
    for key,t in f.groupby(cols):
        for model in MODELS:
            err=(t[model]-t.clean).abs()
            row=dict(zip(cols,key),n=len(t),observed=t.clean.mean(),model=model,
                     prediction=t[model].mean(),mae=err.mean(),bias=(t[model]-t.clean).mean())
            for ref in ["gain","lag"]:
                v=err-(t[ref]-t.clean).abs()
                omit=(v.sum()-v)/(len(t)-1)
                row.update({ref+"_wins":sum(v<0),ref+"_min":omit.min(),ref+"_max":omit.max()})
            rows.append(row)
    r=pd.DataFrame(rows)
    r.to_csv("errors.csv",index=False)
    pairs=r.query("order==5 and sample=='paired' and term in ['G','I']")
    print(pairs.pivot(index=["term","part"],columns="model",values="mae").round(6).to_string())

    spectra=pd.read_csv("spectral_animals.csv")
    keys=["sample","state","band"]
    for k,t in spectra.query("band=='fast'").groupby(keys):
        for col in ["cross","pair"]:
            a=t.pivot(index="animal",columns="model",values=col)
            print(k,col,[(name,int((a[name]<a.lag).sum())) for name in ("sharing","combined")])
    by=["sample","state","area","model"]
    v=pd.read_csv("response.csv").groupby(by+["animal"]).mean(numeric_only=True)
    v["mae_mid"]=abs(v.predicted-v.observed)
    v.to_csv("response_animals.csv")
    v.groupby(by).mean().to_csv("response_summary.csv")
    c=pd.read_csv("components.csv")
    print(c[c.area=="DG"].groupby("state")[["fast_only","rho_fast","rho_slow"]].agg(["mean",lambda a:sum(a>1-1e-7)]))
