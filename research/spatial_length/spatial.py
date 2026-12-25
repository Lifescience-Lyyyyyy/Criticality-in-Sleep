"""Chronological splits, contrasts and QC summaries. Run on Colab."""
from itertools import product
import numpy as np
import pandas as pd


def describe(df,keys):
    rows=[]
    for k,g in df.groupby(keys):
        x=g.groupby("animal").value.mean().to_numpy()
        p=np.array(list(product([-1.,1.],repeat=len(x))))@x
        rows.append(dict(zip(keys,k),dates=len(g),mice=len(x),mean=x.mean(),positive=(x>0).sum(),
                         p=(abs(p)>=abs(x.sum())-1e-12).mean(),low=x.min(),high=x.max()))
    return pd.DataFrame(rows)


def spatial():
    p=pd.read_csv("qc.csv")
    p["coincident"]=p.hits.ge(20)&p.hits.ge(.20*p.tested)
    p["similar"]=p.cosine.ge(.95)
    assert np.array_equal(p.suspect,p.coincident|p.similar)
    p[p.stringent].to_csv("candidates.csv",index=False)
    c=p.groupby(["asset","area","pitch"]).agg(pairs=("i","size"),coincident=("coincident","sum"),
        template=("similar","sum"),zero=("zero","sum"),suspect=("suspect","sum"),strict=("stringent","sum"))
    c.to_csv("screening.csv")
    d=pd.read_csv("correlations.csv")
    d["date"]=d.day.replace(dict(first="paired",repeat="paired",extra="paired"))
    data=[]
    cols=["date","state","area","window","cut","asset","animal"]
    for key,t in d.groupby(cols):
        row=dict(zip(cols,key))
        for k,a,b in [("same",t.pitch==0,t.pitch>=1),("near",t.pitch==1,t.pitch>=2)]:
            if a.any() and b.any():
                avg=lambda mask: np.average(t["corr"][mask],weights=t.pairs[mask])
                data.append(dict(row,term=k,value=avg(a)-avg(b),near=avg(a),far=avg(b)))
    df=pd.DataFrame(data)
    df.to_csv("gradients.csv",index=False)
    keys=["date","state","area","window","cut","term"]
    out=describe(df,keys)
    out.to_csv("spatial_summary.csv",index=False)
    print(out.query("cut=='clean' and area=='CA3' and window=='same'").round(5).to_string(index=False))
    full=pd.read_csv("tetrads.csv")
    x=full.pivot(index=["window","animal","asset","cut"],columns="separate",values="delta").reset_index()
    x=x[x.groupby(["window","asset"]).cut.transform("size")==3].copy()
    x["CA3_effect"]=x.neither-x.CA3
    x["DG_effect"]=x.neither-x.DG
    animal=x.groupby(["window","animal","cut"])[["neither","DG","CA3","both","CA3_effect","DG_effect"]].mean()
    animal.to_csv("tetrad_animals.csv")
    print("Eligible",x.asset.nunique())
    print(animal.groupby(["window","cut"]).mean().round(5).to_string())


if __name__=="__main__":
    spatial()
