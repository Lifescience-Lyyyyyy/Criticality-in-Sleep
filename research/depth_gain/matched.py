"""Exploratory sensitivity of the reversed response on the paired NREM subset."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from timing import slope
from measure import AREAS,read,start,field,file,reduce_rate,digest


def compare():
    _,rows,scale=start()
    first={t.get("asset",t.get("asset_id")):t for src in ("sources","repeat_sources","extra") for t in read(src)}
    reserve={t["asset"]:t for t in read("reserved")}
    for r in rows:
        if r["sample"]!="paired" or r["phase"]!="NREM":
            continue
        uid=r["asset"]
        s=next(v for v in rows if v["asset"]==uid and v["state"]=="rest")
        old=first[uid]
        ts=(old["starts" if r["day"]=="extra" else "times"]["NREM"],reserve[uid]["starts"])
        v=[]
        for row,t in zip((r,s),ts):
            with np.load(file(row)) as z:
                f=field(row,z,scale)
                ok=f["ok"]
                for a in AREAS:
                    assert digest(z[a])==row[a]
                v.append(dict(time=np.array(t)[ok],d=f["d"][ok],x=f["x"][ok],
                              **{a:reduce_rate(z[a])[0][ok] for a in AREAS}))
        q,p=v
        diff=abs(q["time"][:,None]-p["time"])
        i,j=linear_sum_assignment(diff)
        assert len(i)==len(q["time"]) and diff.min()>=20-1e-7
        separate=np.flatnonzero(diff.min(0)>=40-1e-7)
        assert len(separate)>=len(i)
        _,k=linear_sum_assignment(diff[:,separate])
        k=separate[k]
        assert diff[:,k].min()>=40-1e-7
        for a in AREAS:
            xx=q["x"]
            b=q["d"]
            energy=(xx**2).sum(1)
            leverage=energy*(b-np.average(b,weights=energy))**2
            use=np.arange(len(b))!=np.argmax(leverage)
            y=q[a]
            yield dict(asset=uid,animal=r["animal"],area=a,blocks=len(i),median_s=np.median(diff[i,j]),
                       disjoint=slope(p["x"][k],p["d"][k],p[a][k]),separation=np.median(diff[i,k]),
                       paired=slope(xx,b,y),near=slope(p["x"][j],p["d"][j],p[a][j]),
                       reserve=slope(p["x"],p["d"],p[a]),omit=slope(xx[use],b[use],y[use]),
                       trimmed=slope(xx[1:-1],b[1:-1],y[1:-1]),max_share=leverage.max()/leverage.sum())


if __name__=="__main__":
    q=pd.DataFrame(compare())
    old=pd.read_csv("slopes.csv").query("sample=='paired' and variant=='main' and phase=='NREM'")
    joint=q.merge(old,on=["asset","area"],validate="1:1")
    assert len(joint)==40 and np.allclose(joint.paired,joint.interaction)
    q.to_csv("matched.csv",index=False)
    t=q.groupby(["area","animal"]).mean(numeric_only=True)
    t.to_csv("matched_animals.csv")
    print(t.groupby("area").mean().round(6).to_string())
    print((t[["paired","near","disjoint","reserve","omit","trimmed"]]>0).groupby("area").sum().to_string())
    for a,g in t.groupby("area"):
        y=g.paired.values
        print(a,"leave out a mouse range",min((y.sum()-y)/6),max((y.sum()-y)/6))
