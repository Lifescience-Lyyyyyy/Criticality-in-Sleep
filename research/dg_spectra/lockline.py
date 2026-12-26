"""Apply the previous line before new labels and test whether count matching matters."""
import numpy as np
import pandas as pd
from redistribute import read,digest,STATES,tilt
from scorestate import predict

KEY=["group","animal","date"]
Y=["distance","W"]
rng=np.random.default_rng(817402)


def held_line():
    v=pd.read_csv("observations.csv")
    d=v.groupby(["state",*KEY])[["early_tilt"]].mean()
    x=(d.loc["NREM"]-d.loc["WAKE"]).rename(columns={"early_tilt":"tilt"})
    u=pd.read_csv("early.csv").groupby(["state",*KEY])[["tilt"]].mean()
    new=(u.loc["NREM"]-u.loc["WAKE"]).reset_index()
    new=new[new.group!="train"].copy()
    new["state"]="change"
    out=[]
    for order,b in pd.read_csv("effects.csv").groupby("order"):
        y=b.pivot(index=KEY,columns="metric",values="actual")
        train=x.join(y).reset_index().query("group=='train'").copy()
        train["state"]="change"
        assert train.animal.nunique()==7 and not set(train.animal)&set(new.animal)
        for name,cols in (("mean",[]),("ratio",["tilt"])):
            # No observed outcomes are available to this function on the new sample.
            z=predict(train,new.assign(distance=0.,W=0.),cols,Y)
            for i,metric in enumerate(Y):
                r=new[KEY+["tilt"]].copy()
                r["order"],r["metric"],r["model"],r["forecast"]=order,metric,name,z[:,i]
                out.append(r)
    pd.concat(out).to_csv("locked.csv",index=False)


def thin(x):
    target=x.sum((1,2)).min(0)
    y=np.empty_like(x)
    for s in (0,1):
        for i,n in enumerate(target):
            y[s,:,:,i]=rng.multivariate_hypergeometric(x[s,:,:,i].ravel(),int(n)).reshape(20,500)
    assert (y.sum((1,2))==target).all()
    return y


def power(x):
    # Raw power, averaged over blocks for every unit in each state.
    return (abs(np.fft.rfft(x,axis=2))**2).mean(1)


def pop(x):
    return np.array([tilt(v) for v in power(x.mean(3))])


def control():
    rows=[]
    for q in read("cohort"):
        if q["reason"]!="pass":continue
        with np.load(q["asset"]+".npz") as f:
            counts=f["DG"]
        assert digest(counts)==q["DG"]
        x=counts[:,20:]
        r=x.mean((1,2))
        both=(r>0).all(0)
        p=power(x)[:,:,both]
        m=np.stack([pop(thin(x)) for _ in range(32)])
        weighted=np.array([tilt(v.mean(1)) for v in p])
        equal=np.array([tilt((v/t).mean(1)) for v,t in zip(p,r[:,both])])
        single=np.array([tilt(v) for v in p])
        robust=(x.sum((1,2))[:,both]>=20).all(0)
        for i,s in enumerate(STATES[:2]):
            rows.append(dict({k:q[k] for k in KEY+["asset"]},state=s,total=pop(x)[i],
                matched=m[:,i].mean(),kept=r.min(0).sum()/r[i].sum(),weighted_active=weighted[i],
                equal_active=equal[i],median_active=np.median(single[i]),n=both.sum(),
                robust_units=robust.sum(),robust_median=np.median(single[i,robust])))
    t=pd.DataFrame(rows)
    assert np.isfinite(t.select_dtypes("number")).all().all()
    t.to_csv("rates.csv",index=False)


def summary():
    # One row per state and date, then equal-weight mice.
    from scorelag import flips
    out=[]
    def contrasts(v,kind):
        a=v.groupby(KEY+["state"]).mean(numeric_only=True).groupby(level=["group","animal","state"]).mean()
        for g,q in a.groupby(level=0):
            for k in q.dropna(axis=1):
                t=q[k].unstack()
                y=t.NREM-t.WAKE
                out.append(dict(group=g,source=kind,term=k,n=len(t),wake=t.WAKE.mean(),
                                nrem=t.NREM.mean(),change=y.mean(),positive=sum(y>0),
                                p=flips(y) if len(t)>1 else np.nan))
    contrasts(pd.read_csv("rates.csv"),"late")
    contrasts(pd.read_csv("early.csv").drop(columns="extra"),"early")
    v=pd.read_csv("diagnostics.csv").query("group!='single'").drop(columns="extra")
    for band in ("slow","fast","upper"):
        v[band+"_excess"]=v[band+"_kept"]-v[band+"_null"]
    for sec,z in v.groupby("seconds"):
        contrasts(z.drop(columns="seconds"),str(sec)+"s")
    pd.DataFrame(out).to_csv("band_changes.csv",index=False)

if __name__=="__main__":
    held_line()
    control()
    summary()
    print("Frozen forecasts and spike-count controls complete")
