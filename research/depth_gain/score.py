"""Read only audited distances and score at mouse level, never per time bin."""
import numpy as np
import pandas as pd

MODELS=["gain","fixed","vary","shift","nrem_only"]
KEYS=["sample","animal","order","asset","day"]


def paired():
    d=pd.read_csv("design.csv")
    old=pd.read_csv("space_fits.csv")
    new=pd.read_csv("depth_fits.csv")
    assert len(new)==1408 and len(old)==6426 and old.valid.all() and new.valid.all()
    s=pd.concat([old,new])
    s=s[~s.id.str.startswith("audit_")].pivot(index="id",columns="order",values="d2")
    assert s.notna().all().all()
    out=[]
    for p in (5,10):
        t=d.copy()
        for k in ("clean","gain","fixed","vary","shift"):
            t[k]=s[p].loc[t[k]].to_numpy()
        t["nrem_only"]=np.where(t.state=="NREM",t.vary,t.fixed)
        out.append(t.assign(order=p,sample=np.where(t.day=="other","other","paired")))
    return pd.concat(out,ignore_index=True)


def endpoints(data):
    y=data.set_index(KEYS+["area","state","seconds"])[["clean"]+MODELS]
    rows=[]
    for part,start,end in [("total",20,2),("early",20,5),("late",5,2)]:
        w=y.xs(end,level="seconds")-y.xs(start,level="seconds")
        dg=w.xs(("DG","NREM"),level=("area","state"))
        ca=w.xs(("CA3","NREM"),level=("area","state"))
        rem=w.xs(("CA3","REM"),level=("area","state"))
        for term,v in dict(G=dg-ca,I=rem-ca.loc[rem.index],DG_NREM=dg,CA3_NREM=ca,CA3_REM=rem).items():
            rows.append(v.reset_index().assign(part=part,term=term))
    return pd.concat(rows,ignore_index=True)


if __name__=="__main__":
    data=paired()
    assert np.allclose(data[data.seconds==5][MODELS].std(axis=1),0.)
    data.to_csv("distances.csv",index=False)
    idx=["sample","order","animal"]
    absolute=data[MODELS].sub(data.clean,axis=0).abs()
    absolute=pd.concat([data[idx],absolute],axis=1).groupby(idx).mean()
    absolute.to_csv("absolute.csv")
    print(absolute.groupby(["sample","order"]).mean().round(6).to_string())
    e=endpoints(data)
    k=idx+["part","term"]
    e.to_csv("endpoints.csv",index=False)
    f=e.groupby(k)[["clean"]+MODELS].mean()
    assert np.allclose(f.xs("early",level="part")+f.xs("late",level="part"),f.xs("total",level="part"))
    f.to_csv("animals.csv")
    cols=["sample","order","term","part"]
    log=[]
    for key,t in f.groupby(cols):
        row=dict(zip(cols,key),n=len(t),observed=t.clean.mean())
        for model in MODELS:
            err=(t[model]-t.clean).abs()
            change=err-(t.fixed-t.clean).abs()
            loo=(change.sum()-change)/(len(t)-1)
            log.append(dict(row,model=model,prediction=t[model].mean(),mae=err.mean(),
                            direction=(t[model]*t.clean>0).sum(),wins_fixed=(change<0).sum(),
                            delta=change.mean(),loo_min=loo.min(),loo_max=loo.max()))
    r=pd.DataFrame(log)
    r.to_csv("errors.csv",index=False)
    print(r.query("order==5 and sample=='paired' and term in ['G','I'] and part=='total'").round(6).to_string(index=False))
