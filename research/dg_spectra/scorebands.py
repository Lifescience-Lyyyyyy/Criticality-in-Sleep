"""Shapley contributions and animal-held-out prediction from the locked table."""
from itertools import permutations
import numpy as np
import pandas as pd
from scorelag import flips
from scorestate import predict

KEY=["group","animal","date"]
Y=["distance","W"]


def attribution(v):
    w=v.unstack("mix")
    result=w[["WWW","NNN"]].copy()
    result["observed"]=w.NNN-w.WWW
    result["rate"],result["residual"],result["shared"]=0.,0.,0.
    for path in permutations(range(3)):
        a=list("WWW")
        for i in path:
            first="".join(a)
            a[i]="N"
            result[["rate","residual","shared"][i]]+=(w["".join(a)]-w[first])/6
    assert np.allclose(result[["rate","residual","shared"]].sum(axis=1),result.observed)
    result["fixed_rate"]=w.WNN-w.WWW
    result["fixed_shared"]=w.NNW-w.WWW
    result["residual_only"]=w.WNW-w.WWW
    result["interaction"]=result.observed-((w.NWW-w.WWW)+(w.WNW-w.WWW)+(w.WWN-w.WWW))
    return result.reset_index()


def targets():
    fits=pd.read_csv("spectra_fits.csv")
    assert fits.valid.all()
    a=pd.read_csv("design.csv").merge(fits[["id","order","d2"]],on="id",validate="one_to_many")
    k=["order",*KEY,"mix"]
    t=a.groupby(k+["seconds"]).d2.mean().unstack()
    t["distance"],t["W"]=t[5],t[2]-t[5]
    t=t[Y].reset_index()
    hi=t[t.order>=10].groupby(k[1:])[Y].mean().reset_index()
    hi["order"]="high"
    v=pd.concat([t,hi]).set_index(k)
    rows=[]
    for m in Y:
        d=attribution(v.loc[v.index.get_level_values("group")!="single",m])
        d["metric"]=m
        rows.append(d)
    z=pd.concat(rows)
    z.to_csv("attribution.csv",index=False)
    stats=[]
    for (p,g,m),q in z.groupby(["order","group","metric"]):
        b=q.groupby("animal").mean(numeric_only=True)
        for term in ("observed","rate","residual","shared","fixed_rate","fixed_shared","residual_only","interaction"):
            s=b[term]
            omit=(s.sum()-s)/(len(s)-1) if len(s)>1 else s
            stats.append(dict(order=p,group=g,metric=m,term=term,n=len(s),mean=s.mean(),positive=sum(s>0),
                sign=sum(s*b.observed>0),mae=(s-b.observed).abs().mean(),low=omit.min(),high=omit.max(),
                p=flips(s) if len(s)>1 else np.nan))
    pd.DataFrame(stats).to_csv("contributions.csv",index=False)
    return v.xs("NNN",level="mix")-v.xs("WWW",level="mix")


def forecasts(target):
    v=pd.read_csv("early.csv").groupby(["state",*KEY])[["tilt","log_rate","equal"]].mean()
    x=v.loc["NREM"]-v.loc["WAKE"]
    rows=[pd.read_csv("locked.csv")]
    for order,v in target.groupby(level="order"):
        t=x.join(v.droplevel(0),validate="one_to_one").reset_index()
        t["state"]="change"
        train=t[t.group=="train"]
        test=t[t.group!="train"]
        assert not set(train.animal)&set(test.animal)
        for model,cols in {"fresh_mean":[],"refit":["tilt"],"rate":["log_rate"],
                           "both":["tilt","log_rate"],"equal":["equal"]}.items():
            z=predict(train,test,cols,Y)
            for i,m in enumerate(Y):
                a=test[KEY+["tilt"]].copy()
                a["metric"],a["model"],a["order"],a["forecast"]=m,model,str(order),z[:,i]
                rows.append(a)
    a=pd.concat(rows)
    y=target.reset_index().melt(["order",*KEY],var_name="metric",value_name="actual")
    y["order"]=y.order.astype(str)
    q=a.merge(y,on=["order",*KEY,"metric"],how="left",validate="many_to_one")
    assert q.notna().all().all()
    q["error"]=abs(q.actual-q.forecast)
    q.to_csv("forecasts.csv",index=False)
    unseen=pd.read_csv("early.csv").groupby(KEY).extra.all()
    sub=q.set_index(KEY).join(unseen).reset_index()
    sub=sub[(sub.group=="test")&sub.extra].copy()
    sub["group"]="extra_dates"
    b=pd.concat([q,sub]).groupby(["order","group","metric","animal","model"]).error.mean().unstack()
    b.to_csv("errors.csv")
    rows=[]
    for (p,g,m),z in b.groupby(level=["order","group","metric"]):
        for col in z:
            ref="mean" if col in ("ratio","mean") else "fresh_mean"
            diff=z[ref]-z[col]
            omit=(diff.sum()-diff)/(len(diff)-1) if len(diff)>1 else diff
            rows.append(dict(order=p,group=g,metric=m,model=col,reference=ref,n=len(z),
                mae=z[col].mean(),gain=diff.mean(),better=sum(diff>0),low=omit.min(),high=omit.max(),
                p=flips(diff) if len(diff)>1 else np.nan))
    u=pd.DataFrame(rows)
    u.to_csv("scores.csv",index=False)
    print(u.query("order=='high' and model=='ratio'").round(5).to_string(index=False))


if __name__=="__main__":
    forecasts(targets())
