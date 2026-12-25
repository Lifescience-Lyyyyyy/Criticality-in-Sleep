"""Paired matched auto/cross spectra and short vs full covariance. Run in Colab."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import circulant, toeplitz
from detail import projected, stationary
from fetch import AREAS, STATES
from spectral import spectra, cov


def gamma(c, n):
    return c[1:11]/c[0]*(1-1/(500*n))


def curves(p, n):
    c = cov(p)
    return {w:gamma(projected(circulant(c),25*w),n) for w in (20,2)}


def short(g, n):
    c = stationary(g)
    return {w:gamma(projected(c,25*w),n) for w in (20,2)}


def reference(file):
    return {r["id"]:np.array(r["gamma"]) for r in json.load(open(file+".json"))}


def check():
    # An exact average over 50 possible origins for a toy population.
    y = np.random.default_rng(7).normal(size=(4,500))
    c = np.zeros(11)
    for i in range(50):
        v = np.roll(y,i,axis=1).reshape(-1,50)
        v = (v-v.mean(1,keepdims=True)).reshape(y.shape)
        c += np.array([np.mean(v*np.roll(v,j,axis=1)) for j in range(11)])/50
    p = np.mean(abs(np.fft.rfft(y,axis=1)/500)**2,axis=0)
    assert np.allclose(projected(circulant(cov(p)),50),c,atol=1.e-12)
    assert np.allclose(curves(p,4)[2],gamma(c,4))


def bands(x,m):
    power,own,_ = spectra(x,m)
    full = power.mean(0)
    full[0] = own[0] = 0.
    hz = np.arange(251)/20
    slow = (hz>=.05)&(hz<=.5)
    return dict(own=own,full=full,fast=np.where(slow,own,full),slow=np.where(slow,full,own))


def main():
    dc,drift,detail = map(reference,["dc","drift","detail"])
    fits,stats = [],[]
    for r in json.load(open("sessions.json")):
        day,animal,n,m = (r[k] for k in ["day","animal","blocks","m"])
        with np.load(day+"_"+animal+".npz") as z:
            for state in STATES:
                for area in AREAS:
                    key = dict(day=day,animal=animal,area=area,state=state)
                    uid = "_".join((day,animal,area,state))
                    x = z[area+"_"+state].reshape(n,500,8,-1).sum(2).astype(float)
                    ps = bands(x,m)
                    tab = {k:curves(p,n) for k,p in ps.items()}
                    tab["selfshort"] = short(tab["own"][20],n)
                    err = [max(abs(tab["full"][20]-dc[uid+"_111"]))]
                    for w,g in short(tab["full"][20],n).items():
                        err.append(max(abs(g-detail[uid+"_null"+str(w)])))
                    y = x.reshape(n*10,50,-1)
                    y = (y-y.mean(1,keepdims=True)).reshape(x.shape)
                    v = gamma(cov(spectra(y,m)[0].mean(0)),n)
                    err.append(max(abs(v-drift[uid+"_2"])))
                    assert max(err)<1.e-9, (uid,err)
                    for mode,d in tab.items():
                        for w,g in d.items():
                            if mode=="full" and w==20:
                                continue
                            assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
                            fits.append(dict(**key,id=uid+"_"+mode+str(w),mode=mode,seconds=w,
                                  bins=n*500,width_ms=40,gamma=g.tolist(),order=5,alternate_order=10,
                                  residual_5=None,residual_10=None))
                    stats.append(dict(**key,error=max(err),m=m,blocks=n,
                                      **{k:2*p[1:11].sum() for k,p in ps.items() if k in ("own","full")},
                                      **{k+"_variance":cov(p)[0] for k,p in ps.items() if k in ("own","full")}))
    assert len(fits)==len({r["id"] for r in fits})==504
    print("Endpoint and AR(10) replay error",max(r["error"] for r in stats),"rows",len(fits))
    pd.DataFrame(stats).to_csv("power.csv",index=False,float_format="%.12g")
    Path("waves.json").write_text(json.dumps(fits,allow_nan=False)+"\n")


if __name__=="__main__":
    check()
    main()
