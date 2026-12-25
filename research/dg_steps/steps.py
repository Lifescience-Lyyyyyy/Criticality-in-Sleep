"""Cross-fit the DG boundary, independent firing-rate check, and independent OFF detector."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import welch
from events import detect

CUTS = np.arange(2,9)
BASIS = (np.arange(10)[None,:]<CUTS[:,None]).astype(float)
BASIS -= BASIS.mean(1,keepdims=True)
BASIS /= np.linalg.norm(BASIS,axis=1,keepdims=True)


def off(x):
    # Vectorized equivalent of events.detect with no padding across blocks.
    edges = np.diff(np.pad((x==0).astype(np.int8),((0,0),(1,1))),axis=1)
    row,b = np.where(edges==1)
    e = np.where(edges==-1)[1]
    k = (b>=2)&(e<=x.shape[1]-2)&(e-b>=2)&(e-b<=10)
    row,b,e = row[k],b[k],e[k]
    keep = (x[row,b-2]>0)&(x[row,e+1]>0)
    row,b,e = row[keep],b[keep],e[keep]
    z = np.zeros(x.shape,np.int8)
    z[row,b] = 1
    z[row,e] = -1
    return np.cumsum(z,axis=1,dtype=np.int8)


def jitter(x,rng):
    w = x.transpose(0,2,1).reshape(-1,50)
    ix = np.arange(50)[None,:]-rng.integers(0,50,(len(w),1))
    return w[np.arange(len(w))[:,None],ix].reshape(len(x),-1,500).sum(1)


def depth(v):
    x = np.lib.stride_tricks.sliding_window_view(v,5000,axis=1)[:,::2500]
    f,p = welch(x.astype(float),1250,nperseg=5000)
    power = lambda lo,hi:p[:,:,(f>=lo)&(f<hi)].sum(axis=2)
    delta = power(.5,4)
    total = power(.5,30)
    assert np.all(total>delta) and np.all(delta>0)
    return {"delta":100*delta/total,"logdelta":np.log(delta),"theta":100*power(5,10)/total}


def moving(x,w=100):
    c = np.pad(x.astype(float).cumsum(1),((0,0),(1,0)))
    return (c[:,CUTS*50+w]-2*c[:,CUTS*50]+c[:,CUTS*50-w])/w


def aligned(diff,k,sign):
    # Positive for larger marker values on the lower firing side.
    raw = diff[np.arange(len(k)),k]
    total = diff.reshape(-1,6,len(CUTS)).sum(1)[np.arange(len(k))//6,k]
    return sign*raw,sign*(total-raw)/5


def one(a,b,c,lfp,rng):
    n = len(a)
    r = a.sum(2).reshape(n,10,50).mean(-1)
    coef = r@BASIS.T
    k = np.abs(coef).argmax(axis=1)
    sign = np.sign(coef[np.arange(n),k])
    sign[np.ptp(r,axis=1)==0] = 0
    read = b.mean(axis=2)/.04
    real = off(c.sum(axis=2))
    sham = np.mean([off(jitter(c,rng)) for _ in range(16)],axis=0)
    yy = read.reshape(n,10,50)
    expect = np.sum(real.reshape(n,10,50).sum(2)*yy.mean(2))
    m = {"rate":-moving(read),"near_rate":-moving(read,25),
         "off":100*moving(real),"jitter":100*moving(sham),
         "excess":100*moving(real-sham),"near_excess":100*moving(real-sham,25)}
    for name,v in lfp.items():
        m[name] = v[:,CUTS]-v[:,CUTS-2]
    data = {"sign":sign,"cut":2*CUTS[k]}
    for name,d in m.items():
        raw,ctrl = aligned(d,k,sign)
        data[name] = raw-ctrl
        if name in ("rate","off","jitter","delta"):
            data[name+"_raw"] = raw
    return pd.DataFrame(data),np.sum(real*read),expect,real.mean()


def session(r,old):
    rng = np.random.default_rng(2501+int(r["asset"][:8],16))
    with np.load(r["asset"]+".npz") as z:
        x = z["counts"]
        lfp = depth(z["lfp"])
    h = min(12,x.shape[2]//3)
    assert h>=5 and x.shape[:2]==(len(r["starts"]),500) and len(x)%6==0
    previous = old.get(r["asset"],[])
    overlap = sum(any(abs(t-u)<20-1.e-7 for u in previous) for t in r["starts"])
    frames = []
    actual,expected,occ = 0,0,0
    for _ in range(12):
        groups = rng.permutation(x.shape[2])[:3*h].reshape(3,h)
        for j in range(3):
            a,b,c = [x[:,:,k] for k in np.roll(groups,j,axis=0)]
            d,ev,ref,frac = one(a,b,c,lfp,rng)
            actual += ev
            expected += ref
            occ += frac
            frames.append(d)
    all_rows = pd.concat(frames)
    key = dict(animal=r["animal"],day=r["day"],asset=r["asset"],blocks=len(x),overlap=overlap,
               h=h,held=actual/expected,occupancy=100*occ/36)
    out = []
    for name,sel in [("both",all_rows.sign!=0),("up",all_rows.sign<0),("down",all_rows.sign>0)]:
        v = all_rows.loc[sel]
        out.append(dict(**key,direction=name,candidates=len(v),**v.drop(columns="sign").mean().to_dict()))
    print(r["animal"],r["day"],h,len(x),round(actual/expected,3),flush=True)
    return out


def check():
    rng = np.random.default_rng(1)
    x = rng.poisson(.15,(30,500,7))
    y = x.sum(2)
    ref = np.zeros(y.shape)
    for i,row in enumerate(y):
        for a,b in zip(*detect(row)):
            ref[i,a:b]=1
    assert np.array_equal(ref,off(y))
    assert np.array_equal(jitter(x,rng).reshape(-1,50).sum(1),y.reshape(-1,50).sum(1))
    v = np.zeros((6,500))
    v[0,200:] = 1
    assert moving(v)[0,2]==1
    raw,ctrl = aligned(moving(v),np.full(6,2),np.ones(6))
    assert raw[0]==1 and ctrl[0]==0 and np.allclose(ctrl[1:],.2)


if __name__=="__main__":
    check()
    old = {r["asset_id"]:[b["t"] for b in r["blocks"] if b["state"]=="NREM"]
           for r in json.load(open("annotations.json"))}
    data = [r for r in json.load(open("selected.json")) if r["area"]=="DG" and r["eligible"]]
    results = [q for r in data for q in session(r,old)]
    s = pd.DataFrame(results)
    s.to_csv("dg_sessions.csv",index=False,float_format="%.12g")
    v = s[s.direction=="both"].groupby("animal").mean(numeric_only=True)
    assert (v.rate.mean()>0) and (v.rate>0).sum()>len(v)/2
    print("Gate",len(v),(v.rate>0).sum(),v.rate.mean(),v.held.mean(),s[s.direction=="both"].overlap.sum())
    print(v.mean().round(5))
