"""Nested temporal centering and an analytic stationary AR(1) + rate-offset control."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.linalg import toeplitz
from fetch import AREAS, STATES
from spectral import spectra, cov


def centered(x,b,scale):
    if scale=="state":
        return x
    if scale in ("bout",120,60):
        groups = {}
        for i,w in enumerate(b):
            key = (w["bout"],0 if scale=="bout" else int(w["offset"]//scale))
            groups.setdefault(key,[]).append(i)
        y = x.copy()
        for ii in groups.values():
            y[ii] -= x[ii].mean((0,1))
        return y
    z = x.reshape(-1,scale*25,x.shape[2])
    return (z-z.mean(1,keepdims=True)).reshape(x.shape)


def stationary(phi):
    # Expected circular lag covariance of a length-500 stationary AR block and its mean variance.
    k = np.arange(500)
    r = ((500-k)*phi**k+k*phi**(500-k))/500
    return r[:11],r.mean()


def ar_control(phi,b,n,offset=True):
    r,v = stationary(phi)
    inherent = (1-1/n)*v
    extra = max(0.,b*(1-v)/(1-b)-inherent) if offset else 0.
    c = r-v+inherent+extra
    return c[1:]/c[0],extra


def simulation(phi,b,seed):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(256,20,500))
    y[:,:,1:] *= np.sqrt(1-phi**2)
    x = lfilter([1],[1,-phi],y,axis=2)
    g,extra = ar_control(phi,b,20)
    shift = rng.normal(size=(256,20,1))
    shift = (shift-shift.mean(1,keepdims=True))/shift.std(1,keepdims=True)
    x += np.sqrt(extra)*shift
    x -= x.mean((1,2),keepdims=True)
    power = np.mean(abs(np.fft.rfft(x,axis=2))**2,(0,1))
    c = cov(power)
    err = max(abs(c[1:11]/c[0]-g))
    assert err<.008
    return dict(phi=phi,b=b,offset_variance=extra,max_error=err)


def run():
    refs = {}
    for name,mask in [("dg","111"),("dc","111")]:
        for r in json.load(open(name+".json")):
            if r["mask"]==mask:
                refs[name,r["id"][:-4]] = np.array(r["gamma"])
    out,stats = [],[]
    for r in json.load(open("annotations.json")):
        animal,day,m = r["animal"],r["day"],r["m"]
        with np.load(day+"_"+animal+".npz") as z:
            for state in STATES:
                blocks = [b for b in r["blocks"] if b["state"]==state]
                n = len(blocks)
                for area in AREAS:
                    x = z[area+"_"+state].reshape(n,500,8,-1).sum(2).astype(float)
                    uid = "_".join((day,animal,area,state))
                    key = dict(day=day,animal=animal,area=area,state=state)
                    def add(mode,rho):
                        g = rho*(1-1/(500*n))
                        assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
                        out.append(dict(id=uid+"_"+mode,mode=mode,**key,bins=500*n,gamma=g.tolist(),
                                        width_ms=40,order=5,alternate_order=10,residual_5=None,residual_10=None))
                        return g
                    for scale in ("state","bout",120,60,20,10,5,2):
                        y = centered(x,blocks,scale)
                        p = spectra(y,m)[0].mean(0)
                        c = cov(p)
                        if scale=="state":
                            base = c[0]
                            b = p[0]/base
                        if scale in ("state",20):
                            ref = refs["dg" if scale=="state" else "dc",uid]
                            assert max(abs(c[1:11]/c[0]*(1-1/(500*n))-ref))<1.e-10
                        else:
                            add(str(scale),c[1:11]/c[0])
                        stats.append(dict(**key,scale=str(scale),removed=1-c[0]/base,block_fraction=b))
                    assert abs(stats[-4]["removed"]-b)<1.e-10
                    for phi in (.5,.8):
                        g,extra = ar_control(phi,b,n)
                        add("ar"+str(int(phi*10)),g)
                        if state=="NREM" and area=="DG":
                            add("base"+str(int(phi*10)),ar_control(phi,b,n,False)[0])
    df = pd.DataFrame(stats)
    assert len(set(v["id"] for v in out))==len(out)==476
    print("Empirical replays passed, inputs",len(out))
    df.to_csv("variance.csv",index=False,float_format="%.12g")
    Path("drift.json").write_text(json.dumps(out,allow_nan=False)+"\n")


if __name__=="__main__":
    mc = [simulation(phi,b,909+i) for i,(phi,b) in enumerate((p,b) for p in (.5,.8) for b in (0.,.04,.12))]
    pd.DataFrame(mc).to_csv("simulation.csv",index=False)
    print("Maximum Monte Carlo error",max(x["max_error"] for x in mc))
    run()
