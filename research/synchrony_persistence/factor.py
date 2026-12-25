"""Controlled synchrony × persistence experiment. Run with the atlas metrics module."""
import numpy as np

from prepare import register, write

N = 64
MU = .15
GAIN = .90
SIZES = (1,4,16,64)
TIMES = (60,150,400,1200)
SEEDS = range(30700,30716)


def theory(rows, label, size, tau, mu):
    # Grouped telegraph rates and independent Poisson emission.
    f = 1+mu*GAIN**2*size
    gamma = (1-1/f)*np.exp(-40*np.arange(1,11)/tau)
    rows.append(dict(id=f"{label}_{size}_{tau}",group=label,order=5,alternate_order=10,
                     width_ms=40,bins=0,size=size,tau=tau,mu=mu,fano=f,gamma=gamma.tolist()))


def run():
    rows=[]
    for b in SIZES:
        for tau in TIMES:
            theory(rows,"exact",b,tau,MU)
            theory(rows,"matched",b,tau,MU*4/b)
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        switches=rng.random((3000,N))
        initial=rng.choice([-1,1],size=N)
        for tau in TIMES:
            p=(1-np.exp(-40/tau))/2
            z=initial*np.cumprod(1-2*(switches<p),axis=0)
            for b in SIZES:
                # A single Poisson draw per group equals the sum of b conditional draws.
                rate=MU*b*(1+GAIN*z[:,::b])
                x=rng.poisson(rate).sum(1)
                r=register(rows,"trial",seed,str(b),str(tau),x)
                r.update(size=b,tau=tau,mu=MU,fano=r["variance"]/r["mean"])
    assert len(rows)==288
    errors=[]
    for ref in rows[:32:2]:
        samples=[r for r in rows if r["group"]=="trial" and r["size"]==ref["size"] and r["tau"]==ref["tau"]]
        assert len(samples)==len(SEEDS)
        rate=np.mean([r["mean"] for r in samples])
        fano=np.mean([r["fano"] for r in samples])
        est=np.mean([r["gamma"] for r in samples],axis=0)
        errors.append(max(abs(est-ref["gamma"])))
        print(ref["size"],ref["tau"],round(rate,3),round(fano,3),round(errors[-1],4))
        assert abs(rate/(MU*N)-1)<.08 and abs(fano/ref["fano"]-1)<.15
    assert max(errors)<.07
    write(rows,"factor.json")


if __name__=="__main__":
    run()
