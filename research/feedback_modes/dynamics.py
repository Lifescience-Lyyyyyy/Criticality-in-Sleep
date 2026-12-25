"""Second moments of independent stochastic modes. Time is in seconds."""
import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import least_squares
from model import projection, T

TIME=.04*np.arange(T)
WHITE=(TIME==0).astype(float)
FAST=np.exp(-TIME/.04)
GLOBAL=np.exp(-TIME/2)
FIT=np.r_[0:11,12,16,24,32,48,64]
P=projection(T)[FIT]


def rhythm(hz,decay):
    return np.exp(-TIME/decay)*np.cos(2*np.pi*hz*TIME)


def private(white,fast,slow,memory,power,hz,decay):
    return white*WHITE+fast*FAST+slow*np.exp(-TIME/memory)+power*rhythm(hz,decay)


def collective(instant,B,tau,power,hz,decay,v):
    return instant*WHITE+B*np.exp(-TIME/tau)+power*rhythm(hz,decay)+v*GLOBAL


def covariance(p,m):
    return (private(p["white"],p["fast"],p["slow"],p["memory"],p["unit_osc"],p["hz"],p["decay"])/m
            +collective(p["instant"],p["B"],p["tau"],p["local_osc"],p["hz"],p["decay"],p["global_var"]))


def solve(fn,starts,bounds):
    fits=[least_squares(fn,x,bounds=bounds,ftol=1e-11,gtol=1e-11,xtol=1e-11) for x in starts]
    best=min(fits,key=lambda r:r.cost)
    if not best.success:
        raise RuntimeError(best.message)
    return best.x


def fit(target):
    d,c,x=target
    b=(projection(T)@GLOBAL)[16:65]
    v=max(0.,(x[16:65]@b)/(b@b))
    y=solve(lambda a:P@private(*a)-d[FIT],
            [[.55,.22,.1,.4,.12,h,.25] for h in (5.5,7,8.5,9.7)],
            ([0,0,0,.12,0,5,.08],[np.inf,np.inf,np.inf,3,np.inf,10,1.2]))
    hz,decay=y[-2:]
    z=solve(lambda a:100*(P@collective(*a,hz,decay,v)-c[FIT]),
            [[.01,.01,t,.005] for t in (.05,.4,1.5)],
            ([0,0,.02,0],[np.inf,np.inf,3,np.inf]))
    pars=dict(zip(("white","fast","slow","memory","unit_osc","hz","decay",
                   "instant","B","tau","local_osc","global_var"),[*y,*z,v]))
    error=lambda u:np.sqrt(np.mean(u*u))
    return pars,dict(private_rmse=error(P@private(*y)-d[FIT]),
                     pair_rmse=error(P@collective(*z,hz,decay,v)-c[FIT]))


def switch(nrem,rem,mask):
    # Four factors. State dependence in all remaining parameters travels together.
    p=dict(rem if mask&8 else nrem)
    for bit,keys in [(1,["B"]),(2,["tau"]),(4,["unit_osc","local_osc","hz","decay"])]:
        for k in keys:
            p[k]=(rem if mask&bit else nrem)[k]
    return p


def check():
    # Fit after 20 s centering, then predict unseen window lengths.
    a=(.54,.18,.14,.53,.14,7.35,.29)
    b=(.01,.012,.18,.007)
    v=.0014
    d=private(*a)
    c=collective(*b,*a[-2:],v)
    y=projection(T)@np.stack((d,c,v*GLOBAL),axis=1)
    p,_=fit(y.T/y[0,0])
    assert np.allclose([p["B"],p["tau"],p["hz"],p["decay"]],[b[1]/y[0,0],b[2],a[5],a[6]],atol=2e-5)
    for w in (500,125,50):
        H=np.eye(T)-np.kron(np.eye(T//w),np.full((w,w),1/w))
        M=H@toeplitz(d/20+c)@H
        ref=[np.mean(M[np.arange(T),(np.arange(T)+i)%T]) for i in range(11)]
        pred=projection(w)[:11]@covariance(p,20)*y[0,0]
        assert np.max(abs(pred-ref))<1e-7
    q={k:2*x for k,x in p.items()}
    assert switch(p,q,0)==p and switch(p,q,15)==q
    # The recurrent state is stationary with innovation variance 1-rho^2.
    rng=np.random.default_rng(1429)
    rho=np.exp(-.04/b[2])
    angle=.04*2*np.pi*a[5]
    F=np.exp(-.04/a[6])*np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    u=rng.normal(size=2000)
    r=rng.normal(size=(2,len(u)))
    sim=[]
    for _ in range(500):
        u=rho*u+np.sqrt(1-rho*rho)*rng.standard_normal(len(u))
        r=F@r+np.sqrt(1-np.exp(-.08/a[6]))*rng.normal(size=r.shape)
        sim.append(np.sqrt(b[1])*u+np.sqrt(b[3])*r[0])
    t=np.array(sim)
    ac=np.array([(t[:len(t)-i]*t[i:]).mean() for i in range(11)])
    truth=collective(0,*b[1:],*a[-2:],0)[:11]
    delta=max(abs(ac-truth))/truth[0]
    print("Maximum direct simulation error / variance",delta)
    assert delta<.012


if __name__=="__main__":
    check()
