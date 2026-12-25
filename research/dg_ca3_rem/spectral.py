"""Expected matched spectra and factorial spectral interventions. Run on Colab CPU."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.ndimage import uniform_filter1d

from fetch import AREAS, STATES


def spectra(x,m):
    # Complex Fourier coefficients, with DC relative to the whole state's mean.
    n,t,k = x.shape
    z = np.fft.rfft(x-x.mean((0,1)),axis=1)/t
    auto = (abs(z)**2).sum(2)
    total = z.sum(2)
    p = (m/k)*auto + (m*(m-1)/(k*(k-1)))*(abs(total)**2-auto)
    own = (m/k)*auto.mean(0)
    own[0] = p[:,0].mean()
    return p, own, (m/k)*total


def coherence(a,b):
    # Matched-subset power. Distinct block products avoid the in-sample self-product bias.
    p,_,x = a
    q,_,y = b
    z = x*y.conj()
    num = abs(z.sum(0))**2 - (abs(z)**2).sum(0)
    den = p.sum(0)*q.sum(0)-(p*q).sum(0)
    smooth = lambda v: uniform_filter1d(v[1:],11)
    fraction = np.r_[0.,np.clip(smooth(num)/smooth(den),0,1)]
    def band(lo,hi):
        sl = slice(max(1,lo*20),hi*20)
        return num[sl].sum()/den[sl].sum()
    return fraction, band(5,10), band(0,4)


def components(p):
    # Each side of the real spectrum counts once. Only non-DC frequencies are whitened.
    f = np.arange(len(p))*.05
    sm = uniform_filter1d(p[1:],11)
    sm = np.r_[0.,sm]
    left = p[(f>=4)&(f<5)].mean()
    right = p[(f>=10)&(f<11)].mean()
    bg = np.exp(np.interp(f,[4.5,10.5],np.log([left,right])))
    peak = np.where((f>=5)&(f<10),p*np.maximum(0,1-bg/np.maximum(sm,1.e-30)),0.)
    slow = np.where((f>0)&(f<4),p*np.maximum(0,1-left/np.maximum(sm,1.e-30)),0.)
    peak_hz = f[100+np.argmax((sm/bg)[100:200])]
    return peak, slow, peak_hz


def cov(p):
    n = 2*(len(p)-1)
    return np.fft.irfft(p)*n


def white(p,removed):
    # Spread removed variance equally over nonzero frequencies, preserving the block mean.
    out = p-removed
    out[1:] += cov(removed)[0]/(2*len(p)-3)
    assert out.min()>=-1.e-12 and np.isclose(cov(p)[0],cov(out)[0])
    return out


def interventions(x,share):
    p,own,_ = x
    pop = p.mean(0)
    for c, power in enumerate([own,pop]):
        peak, slow, _ = components(power)
        for t,h in product((0,1),repeat=2):
            yield f"{t}{h}{c}",white(power,(1-t)*peak+(1-h)*slow)
    hz = np.arange(len(pop))*.05
    yield "narrow",white(pop,peak*((hz>=6)&(hz<9)))
    yield "uncoupled",white(pop,pop*share)


def energy(p):
    peak,slow,hz = components(p)
    v = cov(p)[0]
    return dict(peak_hz=hz,theta=cov(peak)[0]/v,slow=cov(slow)[0]/v,dc=p[0]/v)


def check():
    from itertools import combinations
    x = np.random.default_rng(42).poisson(.28,(6,500,5)).astype(float)
    p,own,_ = spectra(x,3)
    expected = []
    for ids in combinations(range(5),3):
        y = x[:,:,ids].sum(2)
        y -= y.mean()
        expected.append([np.mean(y*np.roll(y,k,axis=1)) for k in range(11)])
    assert np.allclose(cov(p.mean(0))[:11],np.mean(expected,axis=0))
    assert np.isclose(own[0],p[:,0].mean())
    flat = np.ones(251)
    assert not any(np.any(v) for v in components(flat)[:2])
    line = flat.copy()
    line[150] += 20
    peak, slow, _ = components(line)
    assert peak[150]>0 and not slow.any()
    assert np.allclose(cov(white(line,peak))[0],cov(line)[0])


def main():
    fits, info = [], []
    sessions = json.load(open("sessions.json"))
    old = {}
    for day,name in [("first","pair"),("repeat","repeat")]:
        for row in json.load(open(name+".json")):
            old[day,row["id"]] = np.array(row["gamma"])
    for r in sessions:
        animal,day = r["animal"],r["day"]
        n = r["blocks"]*500
        with np.load(day+"_"+animal+".npz") as z:
            for s in STATES:
                fast, counts = {}, {}
                for a in AREAS:
                    x = z[a+"_"+s]
                    fast[a] = spectra(x,r["m"])
                    counts[a] = spectra(x.reshape(len(x),500,8,-1).sum(2),r["m"])
                share,_,_ = coherence(*counts.values())
                _,theta_coh,slow_coh = coherence(*fast.values())
                for a in AREAS:
                    key = dict(animal=animal,day=day,state=s,area=a)
                    p,own,_ = counts[a]
                    pop = p.mean(0)
                    diag = energy(pop)
                    fine = energy(fast[a][0].mean(0))
                    u = energy(own)
                    orig = old[day,"_".join((animal,a,s,"matched"))]
                    for mask, power in interventions(counts[a],share):
                        v = cov(power)
                        g = v[1:11]/v[0]*(1-1/n)
                        assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
                        name = "_".join((day,animal,a,s,mask))
                        fits.append(dict(id=name,**key,mask=mask,gamma=g.tolist(),width_ms=40,
                                         bins=n,order=5,alternate_order=10,residual_5=None,residual_10=None))
                        if mask=="111":
                            err = max(abs(g-orig))
                    info.append(dict(**key,**diag,peak_5ms=fine["peak_hz"],theta_5ms=fine["theta"],
                                     theta_without_C=u["theta"],slow_without_C=u["slow"],
                                     variance_cross=1-cov(own)[0]/cov(pop)[0],coherence_theta=theta_coh,
                                     coherence_slow=slow_coh,aligned_across=cov(share*pop)[0]/cov(pop)[0],
                                     max_edge_error=err))
    assert len(set(r["id"] for r in fits))==len(fits)==560
    d = pd.DataFrame(info)
    print("Max difference from non-circular lags",d.max_edge_error.max())
    print(d.groupby(["day","area","state"])[["peak_5ms","theta","slow","coherence_theta"]].mean().round(4))
    d.to_csv("spectra.csv",index=False,float_format="%.11g")
    Path("dg.json").write_text(json.dumps(fits,allow_nan=False)+"\n")


if __name__=="__main__":
    check()
    main()
