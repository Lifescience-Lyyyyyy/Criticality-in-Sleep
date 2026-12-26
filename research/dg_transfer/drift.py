"""Post hoc check for reference projection instability. Keep every observation."""
import numpy as np
import pandas as pd
from inputs import read,digest,STATES,band,groups,phase,adjusted,hilbert,sosfiltfilt,CUT,project,cosine
from scorelag import flips

rows=[]
for r in read("verified_transfer"):
    if r["group"]!="test" or r["reason"]!="pass":continue
    with np.load(r["asset"]+".npz") as data:
        d=dict(data)
    assert {k:digest(a) for k,a in d.items()}==r["hash"]
    n=(r["blocks"]+1)//2
    for i,s in enumerate(STATES[:2]):
        f=d["field"][i]
        x=adjusted(d["DG"][i],phase(f))
        y=[band(x[:,:,idx].mean(2)) for idx in groups(np.array(r["shank"]))]
        amp=abs(hilbert(sosfiltfilt(CUT,f,padlen=1250),axis=1))
        ref=band(amp.reshape(len(f),500,50).mean(2))
        ref=(ref/ref[:n].std())[:,:,None]
        a,b=[project(ref,z,n)[0] for z in y]
        u,v=[z[n:] for z in y]
        den=np.linalg.norm(u)*np.linalg.norm(v)
        cross=(a*b).sum()/den
        ratio=ref[n:].std()/ref[:n].std()
        # Predict each late block only from other late blocks. No early coefficients.
        late=[np.empty_like(t) for t in (u,v)]
        for parity in (0,1):
            te=np.arange(len(u))%2==parity
            for z,w in zip([u,v],late):
                beta=np.linalg.lstsq(ref[n:][~te].reshape(-1,1),z[~te].ravel(),rcond=None)[0]
                w[te]=z[te]-ref[n:][te]@beta
        ma={k:r[k] for k in ['animal','date','asset']}
        rows.append(dict(ma,state=s,ratio=ratio,cos=cosine(a,b),fixed=cross,
                    refit_cos=cosine(*late),refit_fixed=(late[0]*late[1]).sum()/den,
                    original=cosine(u,v),error_ratio=np.sum(a*a+b*b)/np.sum(u*u+v*v)))
d=pd.DataFrame(rows)
idx=["animal","date","asset","state"]
old=pd.read_csv("components.csv").query("group=='test'").set_index(idx).loc[d.set_index(idx).index]
assert np.allclose(d.fixed,old.remaining) and np.allclose(d.cos,old.late)
print(d.nlargest(3,"error_ratio").round(4).drop(columns="asset").to_string(index=False))
d.to_csv("stability.csv",index=False)
for k in ["fixed","cos","refit_fixed","refit_cos","original"]:
    t=d.groupby(["animal","date","state"])[k].mean().groupby(["animal","state"]).mean().unstack()
    v=t.NREM-t.WAKE
    omit=(v.sum()-v)/6
    print(k,t.WAKE.mean(),t.NREM.mean(),v.mean(),sum(v>0),flips(v),omit.min(),omit.max())
