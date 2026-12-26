"""Cross-fitted theta regression and independent peak attenuation on locked REM blocks."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt, hilbert

from unitslope import read, digest
from sample import covariance, SECONDS

F = np.fft.rfftfreq(500,.04)
BAND = (F>=5)&(F<=10)
CUT = butter(4,[5,12],btype="bandpass",fs=1250,output="sos")


def centre(x):
    return x-x.mean(1,keepdims=True)


def phase(field):
    a = hilbert(sosfiltfilt(CUT,field,padlen=1250),axis=1)
    return centre((a/abs(a)).reshape(len(a),500,50).mean(2))


def regress(x,p,parity):
    u = np.stack([p.real,p.imag],axis=2)
    y = centre(x)
    residual = x.copy()
    for test in (parity,~parity):
        train = u[~test].reshape(-1,2)
        beta = np.linalg.lstsq(train,y[~test].reshape(-1,x.shape[2]),rcond=None)[0]
        residual[test] -= u[test]@beta
    return residual


def spectrum(x,m):
    # Expected power of the average of m distinct units.
    z = np.fft.rfft(centre(x),axis=1)/500
    k = x.shape[2]
    own = np.mean(abs(z)**2,axis=(0,2))
    pair = (k*np.mean(abs(z.mean(2))**2,axis=0)-own)/(k-1)
    return pair+(own-pair)/m


def attenuate(x,s):
    smooth = gaussian_filter1d(s,7)
    low = smooth[(F>=4)&(F<5)].mean()
    high = smooth[(F>10)&(F<=11.5)].mean()
    bg = np.exp(np.interp(F,[4.5,10.75],np.log([low,high])))
    gain = np.ones_like(s)
    gain[BAND] = np.sqrt(np.minimum(1,bg[BAND]/smooth[BAND]))
    return np.fft.irfft(np.fft.rfft(x,axis=1)*gain[None,:,None],axis=1)


def projection(x,p,m):
    u = np.stack([p.real,p.imag],axis=2).reshape(-1,2)
    y = centre(x).reshape(len(u),-1)
    b = np.linalg.lstsq(u,y,rcond=None)[0]
    v = u@b
    own = (v*v).mean()
    k = v.shape[1]
    pair = (k*np.mean(v.mean(1)**2)-own)/(k-1)
    return pair+(own-pair)/m


def extend(g):
    # Conditional Yule-Walker recurrence for the stationary AR(5) covariance.
    a = np.linalg.solve(toeplitz(np.r_[1.,g[:4]]),g[:5])
    h = g.copy()
    for j in range(5,10):
        h[j] = a@h[j-5:j][::-1]
    ar = np.linalg.solve(toeplitz(np.r_[1.,h[:-1]]),h)
    assert np.allclose(ar,np.r_[a,np.zeros(5)],atol=1e-10,rtol=0)
    return h


def test():
    t = np.arange(25000)/1250
    p = phase(np.tile(np.cos(2*np.pi*8*t),(6,1)))
    x = 2+p.real[:,:,None]*np.array([1.,.3,.9])+p.imag[:,:,None]*np.array([.8,-.5,.3])
    assert np.allclose(regress(x,p,np.arange(6)%2==1),2)
    assert np.allclose(extend(.7**np.arange(1,11)),.7**np.arange(1,11))
    z = np.random.default_rng(52).normal(size=x.shape)
    assert np.allclose(attenuate(z,np.ones(len(F))),z)


def synthetic():
    # Analytic finite block covariance after segment centring, including circular wrap.
    lag = np.arange(500)*.04
    background = .6*(lag==0)+.25*np.exp(-lag/.16)+.15*np.exp(-lag/1.8)
    for frac,hz,tau in [(0,0,1)]+[(r,f,t) for r in (.05,.15) for f in (6,8,10) for t in (.1,.5)]:
        c = toeplitz(background+frac*np.exp(-lag/tau)*np.cos(2*np.pi*hz*lag))
        for sec in (5,2):
            v = c.reshape(500,-1,sec*25)
            v = (v-v.mean(2,keepdims=True)).reshape(500,500).T.reshape(500,-1,sec*25)
            v = (v-v.mean(2,keepdims=True)).reshape(500,500)
            yield frac,hz,tau,sec,np.array([np.roll(v,i,axis=0).trace()/500 for i in range(11)])


def run():
    w = pd.read_csv("profiles.csv").query("rule=='both' or (rule=='first' and kind=='equal')")
    old = w.set_index(["asset","area","kind","seconds"]).id
    prior = {q["id"]:q for q in read("space")+read("phase")}
    src = {r["asset"]:r for r in read("verified") if r["state"]=="REM"}
    rng = np.random.default_rng(61704)
    profiles,rows,checks,err = [],[],[],[]

    def save(meta,g,bins):
        assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
        if meta["signal"]=="raw" and meta["history"]=="measured":
            uid = old[meta["asset"],meta["area"],meta["kind"],meta["seconds"]]
            assert prior[uid]["bins"]==bins
            err.append(np.max(abs(g-prior[uid]["gamma"])))
        else:
            uid = "t"+str(len(profiles))
            profiles.append(dict(id=uid,bins=bins,width_ms=40,gamma=g.tolist(),order=5,
                                 alternate_order=10,residual_5=None,residual_10=None))
        rows.append(dict(meta,id=uid))

    for row in w.drop_duplicates("asset").itertuples():
        uid = row.asset
        r = src[uid]
        m,n = r["m"],r["blocks"]
        with np.load(uid+".npz") as z:
            assert all(digest(z[k])==r[k] for k in ("field","DG","CA3"))
            p = phase(z["field"])
            parity = np.argsort(np.argsort(z["starts"]))%2==1
            sham = p*np.exp(2j*np.pi*rng.random((n,1)))
            counts = {a:z[a].astype(float) for a in ("CA3","DG")}
        with np.load(uid+"_class.npz") as labels:
            yes = labels["firstP"].any(1)
        for area,x in counts.items():
            base = dict(asset=uid,animal=row.animal,date=row.date,area=area)
            s = spectrum(x,m)
            signals = dict(raw=x,residual=regress(x,p,parity),sham=regress(x,sham,parity),peak=attenuate(x,s))
            for name,y in signals.items():
                power = spectrum(y,m)
                assert np.allclose(y.mean(1),x.mean(1),atol=1e-12)
                c = covariance(y,m)
                assert np.allclose(np.fft.irfft(power)[:11]*500,c[:,0].mean(0))
                meta = dict(base,signal=name)
                checks.append(dict(meta,locked=projection(y,p,m),band=power[BAND].sum()*2,
                                   variance=c[:,0,0].mean(),low=power[(F>0)&(F<5)].sum()*2))
                kinds = {"observed":c.mean(0)}
                if min(yes.sum(),(~yes).sum())>=3:
                    kinds["equal"] = (c[yes].mean(0)+c[~yes].mean(0))/2
                for kind,arr in kinds.items():
                    for sec,v in zip(SECONDS[1:],arr[1:]):
                        g = v[1:]/v[0]*(1-1/(500*n))
                        h = extend(g)
                        info = dict(meta,kind=kind,seconds=sec,extra_rms=np.mean((g[5:]-h[5:])**2)**.5)
                        save(dict(info,history="measured"),g,500*n)
                        if name in ("raw","residual"):
                            save(dict(info,history="continued"),h,500*n)
    assert len(err)==156 and max(err)<1e-9
    for frac,hz,tau,sec,c in synthetic():
        info = dict(signal="synthetic",history="measured",fraction=frac,hz=hz,tau=tau,seconds=sec)
        save(info,c[1:]/c[0]*(1-1/10000),10000)
    q = pd.DataFrame(checks)
    a = q.pivot(index=["asset","area"],columns="signal",values="locked")
    assert a.residual.median()<min(a.raw.median(),a.sham.median())
    profiles.extend(dict(q,id="audit_"+q["id"]) for q in read("triad")[:8])
    q.to_csv("removal.csv",index=False)
    pd.DataFrame(rows).to_csv("windows_theta.csv",index=False)
    Path("theta.json").write_text(json.dumps(profiles,separators=(",",":"),allow_nan=False)+"\n")
    print(len(rows),len(profiles),max(err),a.median().to_dict())


if __name__=="__main__":
    test()
    run()
