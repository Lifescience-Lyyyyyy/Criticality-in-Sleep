"""Paired NREM and REM interventions in covariance space. Run on Colab CPU."""
import json
from pathlib import Path
from itertools import permutations
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from fetch import AREAS, STATES
from spectral import spectra, cov

T,L=500,50
H=np.arange(1,11)
Q=H/L
WHITE=-np.ones(10)/(T-1)
LOCAL_NULL=-(1-Q)/(L-1)


def moments(x,m):
    p,own,_=spectra(x,m)
    return cov(p.mean(0))[:11],cov(own)[:11]


def bin_stats(x,m):
    # Expected randomized m-unit subset, before dividing by the population variance.
    k=x.shape[-1]
    u=x.reshape(len(x),T//L,L,k).mean(2)
    a=u.sum(2)
    def both(shift):
        diag=np.mean((u*np.roll(u,shift,axis=1)).sum(2))
        cross=np.mean(a*np.roll(a,shift,axis=1))-diag
        return np.array([m/k*diag+m*(m-1)/(k*(k-1))*cross,m/k*diag])
    return both(0),both(1)


def shuffled(v,b,d):
    # Binwise joint permutation. Values at different positions in one bin are
    # drawn without replacement. Adjacent-bin products include the outer wrap.
    return (1-Q)*(b-(v-b)/(L-1))+Q*d


def stationary(c):
    # Same ten-lag Yule-Walker continuation as sleep_drift/detail.py.
    g=c[1:]/c[0]
    w=np.linalg.solve(toeplitz(np.r_[1.,g[:-1]]),g)
    assert np.max(abs(np.roots(np.r_[1.,-w])))<1
    rho=np.r_[1.,g,np.zeros(T-11)]
    for i in range(11,T):
        rho[i]=w@rho[i-10:i][::-1]
    mat=toeplitz(rho)
    avg=mat.mean(1)
    mat+=avg.mean()-avg[:,None]-avg[None,:]
    mat*=c[0]/np.trace(mat)*T
    bb=mat.reshape(T//L,L,T//L,L).mean((1,3))
    b=np.diag(bb).mean()
    d=np.diag(np.roll(bb,1,axis=0)).mean()
    return shuffled(c[0],b,d),b,d


def unmatched(x,hat,observed,m):
    # Average over different blocks in the same session. Self terms do not change.
    y=np.fft.rfft(x.mean(2)*m)
    u=np.fft.rfft(m*hat)
    paired_elsewhere=(u.sum(0)-u)/(len(x)-1)
    delta=np.mean(abs(u)**2-2*(y.conj()*paired_elsewhere).real,axis=0)
    return observed+np.fft.irfft(delta)[:11]/T


def check():
    # Small exact enumeration of within-bin permutations.
    x=np.array([[2.,1.,4.],[0.,3.,2.]])
    x-=x.mean()
    b=x.mean(1)
    f=np.array([np.r_[i,j] for i in permutations(x[0]) for j in permutations(x[1])])
    v,w=np.mean(x*x),np.mean(b*b)
    for lag in [1,2]:
        want=(1-lag/3)*(w-(v-w)/2)+(lag/3)*b.prod()
        assert np.isclose(np.mean(f*np.roll(f,lag,axis=1)),want)
    var=(T-1)/T
    assert np.allclose(shuffled(var,1/L-1/T,-1/T),var*WHITE)
    rng=np.random.default_rng(574)
    y=rng.normal(size=(6,500,7))
    y-=y.mean(1,keepdims=True)
    p=np.repeat(rng.normal(size=(6,10)),50,axis=1)
    p-=p.mean(1,keepdims=True)
    null=unmatched(y,p,moments(y,4)[0],4)
    assert np.allclose(null,np.mean([moments(y-np.roll(p,j,axis=0)[:,:,None],4)[0] for j in range(1,6)],0))
    return True


def center2(x):
    v=x.reshape(len(x),10,L,-1)
    return (v-v.mean(2,keepdims=True)).reshape(x.shape)


def read(row,state):
    with np.load(row["day"]+"_"+row["animal"]+".npz") as z:
        x=[z[k+"_"+state].reshape(len(z[k+"_"+state]),T,8,-1).sum(2).astype(float) for k in AREAS]
    x=[a-a.mean(1,keepdims=True) for a in x]
    v=[a.reshape(len(a),10,-1).mean(2) for a in x]
    return x,v,float(np.mean(v[0]*v[1])/np.std(v[0])/np.std(v[1]))

def intervention(x,other,m,gain):
    y=x.reshape(len(x),10,-1).mean(2)
    pred=gain*other*np.std(y)/np.std(other)
    hat=np.repeat(pred,L,axis=1)
    e=x-hat[:,:,None]
    local=center2(e)
    assert np.allclose(local,center2(x),atol=1.e-12)
    orig=moments(x,m)[0]
    two=moments(local,m)[0]
    nc=moments(e,m)
    curve=lambda c:c[1:]/c[0]
    means,adj=bin_stats(e,m)
    v=nc[0][0]
    assert np.isclose(v-means[0],two[0])
    excess=[]
    info=dict(gain=gain,r2=1-np.mean((y-pred)**2)/np.mean(y*y),variance=v,
              shared_var=(orig[0]-v)/orig[0])
    for j,name in enumerate(["total","self"]):
        c=nc[j]
        null,b,d=stationary(c)
        mixed=shuffled(c[0],means[j],adj[j])
        excess.append((mixed-null)/v)
        info.update({name+"_bin":means[j]/v,name+"_short":b/v,name+"_next":adj[j]/v,
                     name+"_short_next":d/v,name+"_extra":(means[j]-b)/v})
    shared=curve(orig)-curve(nc[0])
    # Unit autocovariance and the remaining within-region cross terms are disjoint.
    own=excess[1]
    peers=excess[0]-own
    memory=curve(nc[0])-WHITE-excess[0]
    terms=np.array([shared,own,peers,memory])
    g={}
    for code in range(16):
        g[f"m{code:02d}"]=WHITE+np.sum([t if code&(1<<i) else t*0 for i,t in enumerate(terms)],axis=0)
    assert np.allclose(g["m15"],curve(orig)) and np.allclose(g["m14"],curve(nc[0]))
    g["two"]=curve(two)
    g["shuffle2"]=LOCAL_NULL
    g["shuffle20"]=shuffled(v,means[0],adj[0])/v
    b,a=bin_stats(x,m)
    g["intact_shuffle"]=shuffled(orig[0],b[0],a[0])/orig[0]
    g["wrong"]=curve(unmatched(x,hat,orig,m))
    # Direct removal of the putative within-bin ordering component before AR correction.
    g["short_only"]=g["shuffle20"]-excess[0]
    g["order_only"]=curve(nc[0])-g["shuffle20"]+WHITE
    return g,info


def main():
    assert check()
    rows=json.load(open("sessions.json"))
    assert rows==json.load(open("expected.json")) and len(rows)==14
    references={r["id"]:r["gamma"] for path in ("dc.json","drift.json") for r in json.load(open(path))}
    out,stats=[],[]
    for state in STATES:
        corr={r["animal"]:read(r,state)[2] for r in rows if r["day"]=="first"}
        assert len(corr)==7
        for r in rows:
            animal,day,m=r["animal"],r["day"],r["m"]
            x,v,cc=read(r,state)
            gain=np.mean([b for a,b in corr.items() if a!=animal])
            for i,area in enumerate(AREAS):
                g,info=intervention(x[i],v[1-i],m,gain)
                uid="_".join((day,animal,area,state))
                n=len(x[i])*T
                key=dict(day=day,animal=animal,area=area,state=state)
                err=max(np.max(abs(g[k]*(1-1/n)-references[uid+"_"+suffix])) for k,suffix in [("m15","111"),("two","2")])
                assert err<1.e-9,(uid,err)
                smallest=1.
                for mode,h in g.items():
                    h=h*(1-1/n)
                    ev=np.linalg.eigvalsh(toeplitz(np.r_[1.,h])).min()
                    assert ev>0,(uid,mode,ev)
                    smallest=min(smallest,ev)
                    out.append(dict(id=uid+"_"+mode,**key,mode=mode,bins=n,width_ms=40,gamma=h.tolist(),
                                    order=5,alternate_order=10,residual_5=None,residual_10=None))
                stats.append(dict(**key,blocks=len(x[i]),m=m,error=err,min_eig=smallest,corr=cc,**info))
    t=pd.DataFrame(stats)
    print("Endpoints verified",len(t)*2,"max error",t.error.max(),"min eig",t.min_eig.min())
    print(t.groupby(["state","day","area"])[["corr","r2","shared_var","total_extra","self_extra"]].mean().round(5))
    assert len(out)==len({r["id"] for r in out})==56*23
    print(len(out),"inputs")
    t.to_csv("moments.csv",index=False,float_format="%.12g")
    Path("components.json").write_text(json.dumps(out,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
