"""Equal-weight animal inference, with exact signs for the two planned DG comparisons."""
from itertools import product
import pandas as pd
import numpy as np


def analyze():
    s = pd.read_csv("dg_sessions.csv")
    s["sample"] = np.where(s.day=="new","new","original")
    cols = ["rate","rate_raw","near_rate","off","off_raw","jitter","jitter_raw","excess","near_excess",
            "delta","delta_raw","logdelta","theta","held","occupancy"]
    by = s.groupby(["sample","animal","direction"])[cols].mean().reset_index()
    by.to_csv("dg_animals.csv",index=False,float_format="%.12g")
    test = by[by.direction=="both"]
    assert test.animal.nunique()==len(test)
    print("N, blocks, overlap",len(test),s[s.direction=="both"][["blocks","overlap"]].sum().values)
    groups = []
    for sample,u in [("all",by),*by.groupby("sample")]:
        for direct,d in u.groupby("direction"):
            for k in cols:
                x = d[k].to_numpy()
                assert np.isfinite(x).all()
                loo = (x.sum()-x)/(len(x)-1)
                groups.append(dict(sample=sample,direction=direct,metric=k,n=len(x),mean=x.mean(),median=np.median(x),
                                  positive=(x>0).sum(),loo_min=loo.min(),loo_max=loo.max()))
    table=pd.DataFrame(groups)
    table.to_csv("dg_summary.csv",index=False,float_format="%.12g")
    out=[]
    signs=np.array(list(product([-1,1],repeat=len(test))))
    for k in ("excess","delta"):
        x = test[k].to_numpy()
        out.append(dict(target=k,mean=x.mean(),p=np.mean(abs(signs@x)>=abs(x.sum())-1e-12)))
    a,b = sorted(out,key=lambda r:r["p"])
    a["holm"]=min(1,2*a["p"])
    b["holm"]=max(b["p"],a["holm"])
    pd.DataFrame(out).to_csv("tests.csv",index=False)
    print(out)
    print(table[table.direction=="both"].pivot(index="metric",columns="sample",values=["mean","positive"]).round(5).to_string())
    print(by.groupby(["sample","direction"])[["off","jitter","excess","delta","logdelta","rate"]].mean().round(5))
    print(test[["animal","rate","off","jitter","excess","delta","held"]].round(5).to_string(index=False))


if __name__=="__main__":
    analyze()
