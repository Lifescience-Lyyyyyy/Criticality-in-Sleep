"""Second-stage tests. Compare local centering on actual 120 s runs and a stationary null."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from fetch import AREAS, STATES
from spectral import spectra, cov


def stationary(g):
    # The AR coefficients use the same corrected autocorrelations as the MATLAB entrance.
    beta = np.linalg.solve(toeplitz(np.r_[1.,g[:-1]]),g)
    assert np.max(abs(np.roots(np.r_[1.,-beta])))<1
    rho = np.r_[1.,g,np.zeros(489)]
    for k in range(11,500):
        rho[k] = beta@rho[k-10:k][::-1]
    return toeplitz(rho)


def projected(c,w):
    # Apply the projection on each side without forming a dense projection matrix.
    a = c.reshape(-1,w,500)
    a = (a-a.mean(1,keepdims=True)).reshape(500,-1,w)
    v = (a-a.mean(2,keepdims=True)).reshape(500,500)
    return np.array([v[np.arange(500),(np.arange(500)+k)%500].mean() for k in range(11)])


def masked(x,m,keep,local):
    n,t,k = x.shape
    axis = 1 if local else (0,1)
    weights = keep[:,:,None]
    mean = (x*weights).sum(axis,keepdims=True)/weights.sum(axis,keepdims=True)
    z = np.fft.rfft((x-mean)*weights,axis=1)
    auto = (abs(z)**2).sum((0,2))
    total = (abs(z.sum(2))**2).sum(0)
    raw = np.fft.irfft(auto*m/k+(total-auto)*m*(m-1)/(k*(k-1)))[:11]
    pairs = np.fft.irfft((abs(np.fft.rfft(keep,axis=1))**2).sum(0))[:11]
    assert pairs.min()>0
    return raw/pairs


def events(x,m,remove):
    rng = np.random.default_rng(206)
    masks = [~remove]
    indices = np.arange(500)
    for _ in range(32):
        ix = (indices+rng.integers(0,500,(len(x),1)))%500
        masks.append(np.take_along_axis(~remove,ix,axis=1))
    assert np.all(np.sum(masks,axis=2)==masks[0].sum(1)) and masks[0].sum(1).min()>0
    rates = [x[v].mean()/.04 for v in masks]
    v = np.array([[masked(x,m,u,local) for local in (False,True)] for u in masks])
    frac = 1-v[:,1,0]/v[:,0,0]
    return [*v[0],*v[1:].mean(0)],dict(actual=rates[0],sham=np.mean(rates[1:]),
                                        actual_b=frac[0],sham_b=frac[1:].mean())


def main():
    old = {r["id"][:-4]:np.array(r["gamma"]) for r in json.load(open("dc.json")) if r["mask"]=="111"}
    inputs, stats = [],[]
    for r in json.load(open("continuous.json")):
        day,animal,m,n = r["day"],r["animal"],r["m"],r["n"]
        stem = day+"_"+animal
        with np.load("dense_"+stem+".npz") as z,np.load(stem+".npz") as primary:
            for area in AREAS:
                for state in STATES:
                    key = dict(day=day,animal=animal,area=area,state=state)
                    uid = "_".join((day,animal,area,state))
                    def add(mode,c,bins):
                        g = c[1:11]/c[0]*(1-1/bins)
                        assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
                        inputs.append(dict(**key,id=uid+"_"+mode,mode=mode,bins=int(bins),width_ms=40,
                                           gamma=g.tolist(),order=5,alternate_order=10,residual_5=None,residual_10=None))
                    label = area+"_"+state
                    if n:
                        for w in (120,60,20):
                            x = z[label].reshape(-1,25*w,z[label].shape[-1]).astype(float)
                            y = (x-x.mean(1,keepdims=True)).reshape(n*6,500,-1)
                            add("dense"+str(w),cov(spectra(y,m)[0].mean(0)),3000*n)
                    x = primary[label]
                    x = x.reshape(len(x),500,8,-1).sum(2).astype(float)
                    mat = stationary(old[uid])
                    for w in (20,10,5,2):
                        add("null"+str(w),projected(mat,w*25),len(x)*500)
                    if state=="NREM":
                        mask = z["mask"]
                        observed = masked(x,m,np.ones_like(mask),False)
                        assert np.allclose(observed,cov(spectra(x,m)[0].mean(0))[:11])
                        vals,s = events(x,m,mask)
                        for mode,c in zip(("ds","ds20","sham","sham20"),vals):
                            add(mode,c,(~mask).sum())
                        stats.append(dict(**key,**s))
    print(len(inputs),"fits requested;",len(stats),"paired event controls")
    assert len({r["id"] for r in inputs})==len(inputs)
    pd.DataFrame(stats).to_csv("event_rates.csv",index=False,float_format="%.11g")
    Path("detail.json").write_text(json.dumps(inputs,allow_nan=False)+"\n")


if __name__=="__main__":
    assert np.isclose(projected(np.eye(500),50)[0],.98)
    main()
