"""Label cortical firing troughs without reading hippocampal spike arrays."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks

fs=25
band=butter(3,[.5,4],fs=fs,btype="bandpass",output="sos")


def masks(x):
    # One count per event per contributing bin. Centers are at least ten bins apart.
    u=sosfiltfilt(band,x-x.mean(1,keepdims=True),axis=1)
    z=np.zeros(x.shape)
    for i,row in enumerate(u):
        idx=find_peaks(-row,height=row.std(),distance=10)[0]
        z[i,idx[(idx>=25)&(idx<len(row)-25)]]=1
    assert z.sum()>0
    center=sum(np.roll(z,j,axis=1) for j in range(-2,3))
    control=sum(np.roll(center,j,axis=1) for j in [-22,-17,-12,12,17,22])/6
    assert np.isclose(center.sum(),control.sum())
    return center,control


def compare(v,event,control):
    x=v.reshape(event.shape)
    return np.array([(x*q).sum()/q.sum() for q in (event,control)])


def detect(r):
    uid=r["asset"]
    area="cortex" if r["area"]=="explore" else "RSC"
    with np.load(uid+".npz") as z:
        x=z[area]
    assert sha256(x.tobytes()).hexdigest()==r["hashes"][area]
    n=6 if area=="cortex" else 1
    if n==6:assert np.allclose(np.diff(np.reshape(r["starts"],(-1,6)),axis=1),20)
    x=x.reshape(len(x)//n,500*n,-1,x.shape[2]).sum(2)
    rng=np.random.default_rng(int(uid[:8],16)+498)
    out=[]
    for _ in range(12):
        halves=np.array_split(rng.permutation(x.shape[2]),2)
        for a,b in (halves,halves[::-1]):
            center,control=masks(x[:,:,a].mean(-1))
            held=compare(x[:,:,b].mean(-1)*fs,center,control)
            out.append([*held,center.sum()/5])
    ev,sham=masks(x.mean(-1))
    val,ctrl,events=np.mean(out,axis=0)
    np.savez_compressed(uid+".events.npz",ev=ev,sham=sham)
    return dict(asset=uid,animal=r["animal"],area=area,units=x.shape[2],seconds=x.shape[0]*x.shape[1]/fs,
                full_events=int(ev.sum()/5),split_events=events,center=val,control=ctrl,ratio=val/ctrl,
                mask_sha256=sha256(ev.tobytes()+sham.tobytes()).hexdigest())


if __name__=="__main__":
    t=pd.DataFrame([detect(r) for r in json.load(open("pairs.json")) if r["ds"]=="001695"])
    assert len(t)==18 and (t.full_events>0).all()
    t.to_csv("markers.csv",index=False,float_format="%.12g")
    a=t.groupby(["area","animal"]).mean(numeric_only=True)
    print(t[["area","animal","units","full_events","ratio"]].round(4).to_string(index=False))
    print(a[["center","control","ratio"]].round(4))
    print("By area",a.groupby(level=0).ratio.mean())
