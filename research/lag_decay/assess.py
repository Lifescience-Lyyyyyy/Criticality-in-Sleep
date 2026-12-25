"""Leave-mouse-out scores and paired spectral deletion after MATLAB audit."""
from itertools import product
import numpy as np
import pandas as pd
import score

MODELS=["gain","vary","amplitude","decay","lag","mean_train"]
DIAG=["full","remove"]


def distances():
    d=pd.read_csv("forecast.csv")
    fits=[]
    for name,n in [("space",6426),("depth",1408),("lag",2168)]:
        f=pd.read_csv(name+"_fits.csv")
        assert len(f)==n and f.valid.all()
        fits.append(f[~f.id.str.startswith("audit_")])
    s=pd.concat(fits).pivot(index="id",columns="order",values="d2")
    out=[]
    for p in (5,10):
        t=d.drop(columns=["fixed","shift"]).copy()
        for k in ["clean"]+MODELS[:-1]+DIAG:
            t[k]=s[p].reindex(t[k]).to_numpy()
        assert t[["clean"]+MODELS[:-1]].notna().all().all()
        assert (t[DIAG].notna().sum(axis=1)==2*((t.seconds<20)&(t.day!="other"))).all()
        by=["state","area","seconds"]
        means=t[t.day!="other"].groupby(by+["animal"]).clean.mean().unstack()
        assert means.shape==(12,7) and means.notna().all().all()
        other=means.rsub(means.sum(axis=1),axis=0)/6
        t["mean_train"]=other.stack().reindex(pd.MultiIndex.from_frame(t[by+["animal"]])).values
        out.append(t.assign(order=p,sample=np.where(t.day=="other","other","paired")))
    return pd.concat(out,ignore_index=True)


def flip(v):
    signs=np.array(list(product([-1,1],repeat=len(v))))
    return (abs(signs@v)>=abs(sum(v))-1e-12).mean()


if __name__=="__main__":
    data=distances()
    data.to_csv("distances.csv",index=False)
    idx=["sample","order","animal"]
    absolute=data[MODELS].sub(data.clean,axis=0).abs()
    absolute=pd.concat([data[idx],absolute],axis=1).groupby(idx).mean()
    absolute.to_csv("absolute.csv")
    print(absolute.groupby(["sample","order"]).mean().round(6).to_string())
    score.MODELS=MODELS+DIAG
    e=score.endpoints(data)
    e.to_csv("endpoints.csv",index=False)
    f=e.groupby(idx+["part","term"])[["clean"]+score.MODELS].mean()
    f.to_csv("animals.csv")
    g=f[["clean"]+MODELS]
    assert np.allclose(g.xs("early",level="part")+g.xs("late",level="part"),g.xs("total",level="part"))
    cols=["sample","order","term","part"]
    log=[]
    deletion=[]
    for key,t in f.groupby(cols):
        row=dict(zip(cols,key),n=len(t),observed=t.clean.mean())
        if row["sample"]=="paired" and row["part"]=="late":
            v=(t.full-t.remove).to_numpy()
            assert np.isfinite(v).all()
            deletion.append(dict(row,full=t.full.mean(),remove=t.remove.mean(),change=v.mean(),
                            positive=(v>0).sum(),p_flip=flip(v),origin_mae=abs(t.full-t.clean).mean()))
        for model in MODELS:
            err=(t[model]-t.clean).abs()
            change=err-(t.gain-t.clean).abs()
            loo=(change.sum()-change)/(len(t)-1)
            log.append(dict(row,model=model,prediction=t[model].mean(),mae=err.mean(),
                            direction=(t[model]*t.clean>0).sum(),wins_gain=(change<0).sum(),
                            wins_amp=(err<(t.amplitude-t.clean).abs()).sum(),
                            delta=change.mean(),loo_min=loo.min(),loo_max=loo.max()))
    r=pd.DataFrame(log)
    r.to_csv("errors.csv",index=False)
    pd.DataFrame(deletion).to_csv("deletion.csv",index=False)
    pairs=r.query("order==5 and sample=='paired' and term in ['G','I']")
    print(pairs.pivot(index=["term","part"],columns="model",values="mae").round(6).to_string())
