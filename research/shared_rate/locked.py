"""Hippocampal readout at locked, independently detected cortical firing troughs."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from markers import compare
from sensitivity import silence
from steps import jitter


def read(r,mark):
    uid=r["asset"]
    with np.load(uid+".events.npz") as z:
        ev,sh=z["ev"],z["sham"]
    assert sha256(ev.tobytes()+sh.tobytes()).hexdigest()==mark.mask_sha256
    out=dict(asset=uid,animal=r["animal"],area=mark.area)
    def add(k,v):
        out[k+"_event"],out[k+"_sham"]=compare(v,ev,sh)
        out[k]=out[k+"_event"]-out[k+"_sham"]
    with np.load(uid+".npz") as z:
        for region in ["CA1","CA3","DG"]:
            if region not in z:continue
            x=z[region]
            v=x.reshape(len(x),500,-1,x.shape[-1]).sum(2)
            if region=="DG": dg=v
            rate=v.mean(-1)*25
            add(region,rate)
            out[region+"_ratio"]=out[region+"_event"]/out[region+"_sham"]
    if mark.area=="cortex":
        rng=np.random.default_rng(7700+int(uid[:8],16))
        data=[]
        for _ in range(12):
            sub=dg[:,:,rng.permutation(dg.shape[2])[:5]]
            data.append(silence(sub.sum(2))[-1])
            data.append(np.mean([silence(jitter(sub,rng))[-1] for _ in range(16)],axis=0))
        a,b=np.mean(data[::2],0),np.mean(data[1::2],0)
        add("raw",a*100)
        add("expected",b*100)
        add("adjusted",(a-b)*100)
        out["occupancy"]=a.mean()*100
    return out


if __name__=="__main__":
    stamps=pd.read_csv("markers.csv").set_index("asset")
    by=stamps.groupby(["area","animal"]).ratio.mean()
    assert (by<1).all()
    rows=[read(r,stamps.loc[r["asset"]]) for r in json.load(open("pairs.json")) if r["asset"] in stamps.index]
    s=pd.DataFrame(rows)
    a=s.groupby(["area","animal"]).mean(numeric_only=True).reset_index()
    print(a[["area","animal","CA3_ratio","CA1_ratio","DG_ratio","raw","expected","adjusted","occupancy"]].round(4).to_string(index=False))
    print(s[s.area=="cortex"].round(4).T.to_string())
    s.to_csv("locked_sessions.csv",index=False,float_format="%.12g")
    a.to_csv("locked_animals.csv",index=False,float_format="%.12g")
