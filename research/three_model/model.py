"""Moment fit of a private AR process with delayed local feedback and a global drive."""
from functools import lru_cache
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, toeplitz
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter

N,T=64,500
RHO=np.exp(-.04/.12)
PHI=np.exp(-.04/2)
LAGS=np.arange(T)
LONG=[8,16,32,64]
LOCAL=[0,1,2,4]+LONG


@lru_cache(None)
def projection(w):
    # P T(c) P, averaged along circular diagonals. Collect weights by |i-j|.
    eye=np.eye(T)
    p=eye-np.kron(np.eye(T//w),np.full((w,w),1/w))
    d=toeplitz(LAGS).ravel()
    return np.array([np.bincount(d,weights=(p@np.roll(p,k,axis=0)).ravel())/T
                     for k in range(65 if w==500 else 11)])


def moments(a,J,v,w):
    # State (sqrt(N) * mean(z), sqrt(N) * u). All orthogonal modes retain AR(a).
    F=np.array([[a,0.],[1-RHO,RHO+(1-RHO)*J]])
    S=solve_discrete_lyapunov(F,np.diag([1-a*a,0.]))
    h=np.array([1.,J])
    c0=h@S@h
    c1=h@F@S@h
    # Cayley-Hamilton recurrence for h F^k S h'.
    tr=F.trace()
    pooled=lfilter([c0,c1-tr*c0],[1,-tr,np.linalg.det(F)],(LAGS==0).astype(float))
    A=projection(w)@(a**LAGS)
    B=projection(w)@(PHI**LAGS)
    return A,(projection(w)@pooled-A)/N+v*B,B


def fit(data):
    # One state. Standardized self-minus-pair, pair and between-area moments.
    def loss(x):
        return float(x@x)
    pars={}
    for area,(d,_,_) in data.items():
        def error(a):
            A=projection(T)@(a**LAGS)
            return loss(A[1:4]/A[0]-d[1:4])
        a=minimize_scalar(error,bounds=(-.5,.95),method="bounded").x
        A,_,B=moments(a,0,0,T)
        pars[area]=(a,A[0])
    b=B[LONG]/np.sqrt(np.prod([p[1] for p in pars.values()]))
    x=next(iter(data.values()))[2][LONG]
    v=max(0.,(b@x)/(b@b))
    out={}
    for area,(a,norm) in pars.items():
        pair=data[area][1][LOCAL]
        def error(J):
            return loss(moments(a,J,v,T)[1][LOCAL]/norm-pair)
        j=minimize_scalar(error,bounds=(0,.98),method="bounded").x
        j=min([j,0.,.98],key=error)
        out[area]=(a,j,v)
    return out


def check():
    rng=np.random.default_rng(2106)
    pars=(.21,.74,.004)
    a,j,v=pars
    for w in (500,50):
        C=toeplitz(.93**LAGS)
        p=np.eye(T)-np.kron(np.eye(T//w),np.full((w,w),1/w))
        M=p@C@p
        assert np.allclose((projection(w)@C[0])[:11],
                           [np.mean(M[LAGS,(LAGS+k)%T]) for k in range(11)])
        assert np.max(abs(moments(a,0,0,w)[1]))<1e-12
    # Direct time recursion for the sampled and remaining group means and global input.
    n,m=2200,20
    z1=z2=u=g=0.
    y=np.empty((n,T))
    for i in range(-400,T):
        e=rng.standard_normal((3,n))
        z1=a*z1+np.sqrt((1-a*a)/m)*e[0]
        z2=a*z2+np.sqrt((1-a*a)/(N-m))*e[1]
        g=PHI*g+np.sqrt(1-PHI**2)*e[2]
        if i>=0:
            y[:,i]=z1+j*u+np.sqrt(v)*g
        u=RHO*u+(1-RHO)*((m*z1+(N-m)*z2)/N+j*u)
    for w in (500,50):
        A,C,_=moments(*pars,w)
        theory=(A/m+C)[:11]
        x=y.reshape(n,-1,w)
        x=(x-x.mean(-1,keepdims=True)).reshape(n,T)
        observed=np.array([np.mean(x*np.roll(x,i,axis=1)) for i in range(11)])
        err=np.max(abs(observed-theory))/theory[0]
        print("recursion vs analytic, max error / variance",w,err)
        assert err<.01
    A,C,B=moments(*pars,T)
    r=fit({area:np.array([A,C,v*B])/A[0] for area in ("DG","CA3")})
    assert np.allclose(r["DG"],pars,atol=1e-5)


if __name__=="__main__":
    check()
