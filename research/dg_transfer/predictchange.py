"""Frozen source-only transfer. Mouse-weighted loss across dates."""
from itertools import permutations
import pandas as pd
import numpy as np
from scorestate import predict
from scorelag import flips

KEY=["animal","date"]
TARGET=["distance","W"]


def paired(df,names):
    v=df.set_index(["state",*KEY])[names]
    delta=(v.loc["NREM"]-v.loc["WAKE"]).reset_index()
    delta["state"]="change"
    assert not delta.isna().any().any()
    return delta


def changes(data):
    measures=["original","first","second","remaining","late","amp_only","aligned","shifted"]
    rows=[]
    for g,t in data.groupby("group"):
        m=t.groupby(["animal","state"])[measures].mean()
        for k in measures:
            v=m[k].unstack().dropna()
            if not len(v):continue
            d=v.NREM-v.WAKE
            rows.append(dict(group=g,metric=k,wake=v.WAKE.mean(),nrem=v.NREM.mean(),
                             change=d.mean(),n=len(d),positive=sum(d>0),p=flips(d)))
    pd.DataFrame(rows).to_csv("changes.csv",index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def assemble():
    comp=pd.read_csv("components.csv")
    # Average sessions within date before averaging dates within animal.
    idx=["group",*KEY,"state"]
    c=comp.groupby(idx).mean(numeric_only=True).reset_index()
    changes(c)
    a=pd.read_csv("transfer_fits.csv")
    assert a.valid.all()
    d=pd.read_csv("design.csv").merge(a[["id","order","d2"]],on="id",validate="one_to_many")
    v=d.groupby(idx+["order","seconds"]).d2.mean().unstack()
    v["distance"]=v[5]
    v["W"]=v[2]-v[5]
    v=v[TARGET].reset_index()
    high=v[v.order>=10].groupby(idx)[TARGET].mean().reset_index()
    high['order']="high"
    tab=pd.concat([v,high]).merge(c,on=idx,validate="many_to_one")
    assert len(tab)==5*(c.group!="external").sum()
    tab.to_csv("endpoints.csv",index=False)
    return tab


def evaluate(t):
    source=pd.read_csv("features.csv").query("p=='high'")
    prev=paired(source,TARGET+["marker"])
    log,rows=[],[]
    for order,z in t.groupby("order",sort=False):
        train=paired(z[z.group=="train"],TARGET+["marker","full","early_raw"])
        test=paired(z[z.group=="test"],TARGET+["marker","early_raw"])
        assert not set(train.animal)&set(test.animal)
        assert len(train)==19 and train.animal.nunique()==7 and test.animal.nunique()>=5
        if order=="high":
            assert np.allclose(prev.marker,train.full)
            print("original vs reduced, change correlation",train.marker.corr(train.full))
        variants=[("reduced",train,"marker"),("raw",train,"early_raw")]
        if order=="high": variants.append(("frozen",prev,"marker"))
        for tag,src,feature in variants:
            base=predict(src,test,[],TARGET)
            pred=predict(src,test,[feature],TARGET)
            for j,y in enumerate(TARGET):
                d=test[KEY].copy()
                d["order"],d["model"],d["metric"]=order,tag,y
                d["x"]=test[feature]
                d["value"]=test[y]
                d["null"]=base[:,j]
                d["forecast"]=pred[:,j]
                d["baseline_error"]=(d.value-d.null).abs()
                d["error"]=(d.value-d.forecast).abs()
                d["gain"]=d.baseline_error-d.error
                log.append(d)
                a=d.groupby("animal").mean(numeric_only=True)
                n=len(a)
                lose=a.gain
                deleted=(lose.sum()-lose)/(n-1)
                # Pair entire animal means, so animals with more dates get no extra weight.
                yhat=a.forecast.to_numpy()
                null=abs(yhat[np.array(list(permutations(range(n))))]-a.value.to_numpy()).mean(1)
                slope=(d.forecast.max()-d.forecast.min())/(d.x.max()-d.x.min())*np.sign(d.x.corr(d.forecast))
                rows.append(dict(order=order,model=tag,metric=y,n=n,base=a.baseline_error.mean(),
                           error=a.error.mean(),gain=lose.mean(),positive=sum(lose>0),p=flips(lose),
                           low=deleted.min(),high=deleted.max(),assignment=np.mean(null<=null[0]+1e-12),
                           slope=slope,offset=d.forecast.mean()-slope*d.x.mean(),mean=d.null.iloc[0],
                           actual=a.value.mean(),r=a.value.corr(a.forecast)))
    pd.concat(log).to_csv("dates.csv",index=False)
    s=pd.DataFrame(rows)
    s.to_csv("transfer_scores.csv",index=False)
    print(s[s.order=="high"].round(5).to_string(index=False))


if __name__=="__main__":
    evaluate(assemble())
