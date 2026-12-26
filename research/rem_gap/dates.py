"""Chronological mouse-date test on previously verified REM windows."""
from itertools import permutations
import numpy as np
import pandas as pd

KEY = ["animal","date"]
PERM = np.array(list(permutations(range(7))))


def windows(t):
    w = t.pivot(index=KEY+["p"],columns="area",values="W")
    assert len(w)==76 and w.notna().all().all()
    w["gap"] = w.CA3-w.DG
    high = w.reset_index().query("p>=10").groupby(KEY)[["CA3","DG","gap"]].mean()
    return {**{str(p):w.xs(p,level="p") for p in (5,10,12,15)},"high":high}


def estimate(series):
    g = series.groupby(level="animal")
    v,n = g.var(),g.size()
    b = g.mean().var()-(v/n).mean()
    return b,v.mean(),b/(v.mean()+b)


def stability(t,split):
    rows,detail = [],[]
    for order,w in windows(t).items():
        for target,s in w.items():
            b,v,r = estimate(s)
            animals = s.index.get_level_values(0).unique()
            drop = [estimate(s.drop(i,level=0))[2] for i in animals]
            values = [s.loc[i].to_numpy() for i in animals]
            first = np.array([a[0] for a in values])
            later = np.array([a[1:].mean() for a in values])
            base = (later.sum()-later)/6
            error = np.array([np.abs(a[1:]-m).mean() for a,m in zip(values,base)])
            losses = np.array([np.abs(a[1:,None]-first).mean(0) for a in values])
            null = losses[np.arange(7),PERM].mean(1)
            same = np.diag(losses)
            rows.append(dict(split=split,p=order,target=target,between=b,within=v,icc=r,
                low=min(drop),high=max(drop),baseline=error.mean(),first=same.mean(),
                wins=sum(same<error),signs=sum(first*later>0),tail=np.mean(null<=null[0]+1e-12)))
            if target=="gap" and order=="high":
                for i,mouse in enumerate(animals):
                    detail.append(dict(split=split,animal=mouse,dates=len(values[i]),day1=first[i],
                          future=later[i],carry_mae=same[i],reference_mae=error[i]))
    return pd.DataFrame(rows),pd.DataFrame(detail)


if __name__=="__main__":
    t = pd.read_csv("per_date.csv").query("model=='test'")
    assert len(t)==152 and np.allclose(t.W,t["2"]-t["5"])
    q,m = stability(t,"late")
    assert len(m)==7 and m.dates.sum()==19 and m.dates.min()>=2
    q.to_csv("dates.csv",index=False)
    m.to_csv("first.csv",index=False)
    print(q.query("target=='gap' or p=='high'").round(6).to_string(index=False))
    print(m.round(4).to_string(index=False))
