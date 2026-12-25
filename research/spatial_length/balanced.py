"""Post hoc. Match the marginal probability of every unit in both pair samples."""
from itertools import combinations
from hashlib import sha256
import numpy as np
import pandas as pd
from extract import read
from response import windows
from spatial import describe


def balanced(x,h):
    rates=windows(x)[0].reshape(-1,len(h))
    scale=np.linalg.norm(rates,axis=0)
    active=scale>0
    z=rates[:,active]/scale[active]
    shank=h[active]
    pools=[np.flatnonzero(shank==s) for s in np.unique(shank)]
    pools=[g for g in pools if len(g)>=2]
    if len(pools)<2:
        return
    corr=z.T@z
    w=np.zeros((2,len(shank),len(shank)))
    for g in pools:
        i,j=np.triu_indices(len(g),1)
        w[0,g[i],g[j]]=1/len(i)
    for g,h in combinations(pools,2):
        w[1][np.ix_(g,h)]=1/(len(g)*len(h))
    w/=w.sum((1,2),keepdims=True)
    margins=(w.sum(1)+w.sum(2))/2
    assert np.allclose(margins[0],margins[1]) and np.allclose(margins.sum(1),1)
    same,apart=(w*corr).sum((1,2))
    return dict(shanks=len(pools),units=sum(map(len,pools)),same=same,apart=apart,value=same-apart)


if __name__=="__main__":
    u=pd.read_csv("units.csv").query("area=='CA3'")
    out=[]
    for source in ("manifest","reserved"):
        for r in read(source):
            if source=="manifest" and r["day"]=="other":
                continue
            key=r["asset"]
            t=u[u.asset==key]
            rest=source=="reserved"
            with np.load(("rest_" if rest else "")+key+".npz") as z:
                for s in (["NREM"] if rest else ["NREM","REM"]):
                    name="CA3" if rest else "CA3_"+s
                    x=z[name]
                    assert sha256(x.tobytes()).hexdigest()==(r["arrays"] if rest else r)[name]
                    for cut in ["clean","strict"]:
                        mask=t[cut].values
                        d=balanced(x[:,:,mask],t.shank.values[mask])
                        if d:
                            out.append(dict(date=r["day"] if rest else "paired",state=s,cut=cut,
                                            animal=r["animal"],asset=key,**d))
    df=pd.DataFrame(out)
    df.to_csv("balanced.csv",index=False)
    tab=describe(df,["date","state","cut"])
    tab.to_csv("balanced_summary.csv",index=False)
    print(tab.round(5).to_string(index=False))
