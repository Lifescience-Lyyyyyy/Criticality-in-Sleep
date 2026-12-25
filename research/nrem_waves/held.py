"""Disjoint readouts, animal-held-out gains and joint-phase surrogates. Colab CPU."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from fetch import AREAS, STATES
from waves import gamma

KEY = ["day","animal","state","area"]
SEED = 20261226
# Normalized contrasts for all 9 possible single breaks in a ten-bin record.
STEP = (np.arange(10)[None,:] < np.arange(1,10)[:,None]).astype(float)
STEP -= STEP.mean(axis=1,keepdims=True)
STEP /= np.linalg.norm(STEP,axis=1,keepdims=True)


def step(x):
    coef = x@STEP.T
    choice = abs(coef).argmax(axis=-1)
    return STEP[choice]*np.take_along_axis(coef,choice[...,None],axis=-1)


def split(z,h,rng):
    # Each half is a mean count per unit per 40 ms.
    x = z.reshape(len(z),500,8,-1).sum(2).astype(float)
    ids = np.array([rng.permutation(x.shape[-1])[:2*h] for _ in range(12)]).reshape(12,2,h)
    a = np.array([x[:,:,i].mean(axis=2) for i in ids.reshape(-1,h)])
    a -= a.mean(axis=-1,keepdims=True)
    return a.reshape(12,2,len(z),500)


def moment(v):
    return np.fft.irfft(v.mean(axis=(0,1,2)))[:11]/500


def collect(a,kind):
    # Average the three coefficients of Cov(Y - beta*X) before fitting any beta.
    v = a.reshape(*a.shape[:-1],10,50).mean(-1)
    y = v[:,::-1]
    yy = np.mean(y*y)
    yf = np.fft.rfft(a[:,::-1])
    moments = {"base":moment(abs(yf)**2),
               "two":moment(abs(np.fft.rfft(a-np.repeat(v,50,axis=-1)))**2)}
    metrics = []
    for name,x in [("wave",v),("step",step(v))]:
        xf = np.fft.rfft(np.repeat(x,50,axis=-1))
        cross = moment((xf*yf.conj()).real)
        auto = moment(abs(xf)**2)
        assert np.isclose(auto[0],np.mean(x*x)) and np.isclose(cross[0],np.mean(x*y))
        # Expected product over all non-identity block pairings.
        shifted = (x.sum(2,keepdims=True)-x)/(x.shape[2]-1)
        metrics.append(dict(source=kind,model=name,xx=auto[0]/yy,xy=cross[0]/yy,sham=np.mean(shifted*y)/yy))
        moments[name] = np.stack([cross,auto])
    return metrics,moments


def controls(a,rng):
    f = np.fft.rfft(a)
    stats,base = collect(a,"data")
    all_phase,results = [],[]
    for _ in range(8):
        angle = rng.uniform(-np.pi,np.pi,(len(a),1,a.shape[2],251))
        angle[:,:,:,0] = 0
        angle[:,:,:,-1] = rng.integers(2,size=angle[:,:,:,-1].shape)*np.pi
        q = np.fft.irfft(f*np.exp(1j*angle))
        if not results:
            g = np.fft.rfft(q)
            assert np.allclose(g[:,0]*g[:,1].conj(),f[:,0]*f[:,1].conj())
        u,d = collect(q,"phase")
        assert np.allclose(d["base"],base["base"])
        all_phase.extend(u)
        results.append(d)
    table = pd.DataFrame(stats+all_phase).groupby(["source","model"],as_index=False).mean()
    null = {k:np.mean([d[k] for d in results],axis=0) for k in base}
    return table,{"data":base,"phase":null}


def timing(z,meta):
    # Joint rate variance at a fixed matched unit count is handled by averaging the splits.
    v = z.reshape(*z.shape[:-1],10,50).mean(-1)
    energy = np.mean(v**2,axis=(0,1,3))
    rows = pd.DataFrame(meta)[["bout","t"]].assign(power=energy).sort_values("t")
    pairs = []
    for _,p in rows.groupby("bout"):
        if len(p)>=2:
            start,end = p.power.iloc[[0,-1]]
            pairs.append((end-start)/(end+start))
    return dict(bouts=len(pairs),late_change=np.mean(pairs) if pairs else np.nan)


def evaluate(rows,moments):
    table = pd.concat(rows,ignore_index=True)
    t = table.query("day=='first' and source=='data'")
    gains = {}
    for (state,area,model),s in t.groupby(["state","area","model"]):
        assert s.animal.nunique()==len(s)==7
        for animal in s.animal:
            train = s[s.animal!=animal]
            gains[(animal,state,area,model)] = train.xy.sum()/train.xx.sum()
    table["gain"] = [gains[a,s,r,m] for a,s,r,m in table[["animal","state","area","model"]].values]
    for name,k in [("r2","xy"),("shift","sham")]:
        table[name] = 2*table.gain*table[k]-table.gain**2*table.xx
    table.to_csv("readout.csv",index=False,float_format="%.12g")
    print(table.groupby(["day","state","area","model","source"])[["gain","r2","shift"]].mean().round(4))
    out = []
    for key,n,models in moments:
        uid = "_".join(key[k] for k in KEY)
        def add(label,c):
            g = gamma(c,n)
            assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
            out.append(dict(**key,id=uid+"_"+label,mode=label,bins=n*500,width_ms=40,
                            gamma=g.tolist(),order=5,alternate_order=10,residual_5=None,residual_10=None))
        add("base",models["data"]["base"])
        for source,d in models.items():
            add(source+"2",d["two"])
            for name in ("wave","step"):
                b = gains[key["animal"],key["state"],key["area"],name]
                xy,xx = d[name]
                add(source+name,d["base"]-2*b*xy+b*b*xx)
    assert len(out)==len({x["id"] for x in out})==196
    Path("held.json").write_text(json.dumps(out,allow_nan=False)+"\n")


def main():
    rng = np.random.default_rng(SEED)
    rows,moments,ordered = [],[],[]
    for r in json.load(open("annotations.json")):
        animal,day,h = r["animal"],r["day"],r["m"]//2
        with np.load(day+"_"+animal+".npz") as f:
            for state in STATES:
                blocks = [x for x in r["blocks"] if x["state"]==state]
                for area in AREAS:
                    key = dict(day=day,animal=animal,state=state,area=area)
                    a = split(f[area+"_"+state],h,rng)
                    metrics,info = controls(a,rng)
                    rows.append(metrics.assign(**key,h=h,blocks=len(blocks)))
                    ordered.append(dict(**key,**timing(a,blocks)))
                    if state=="NREM":
                        moments.append((key,len(blocks),info))
    times = pd.DataFrame(ordered)
    times.to_csv("timing.csv",index=False,float_format="%.12g")
    print(times.groupby(["day","area","state"]).late_change.agg(["mean","count"]))
    evaluate(rows,moments)


if __name__=="__main__":
    assert np.allclose(step(STEP),STEP)
    a = np.random.default_rng(17).normal(size=(2,2,4,500))
    a -= a.mean(axis=-1,keepdims=True)
    _,v = collect(a,"test")
    x = np.repeat(step(a.reshape(2,2,4,10,50).mean(-1)),50,axis=-1)
    y = a[:,::-1]-.67*x
    xy,xx = v["step"]
    assert np.allclose(moment(abs(np.fft.rfft(y))**2),v["base"]-1.34*xy+.67**2*xx)
    assert np.allclose(y.reshape(-1,50)-y.reshape(-1,50).mean(axis=1,keepdims=True),
                       a[:,::-1].reshape(-1,50)-a[:,::-1].reshape(-1,50).mean(axis=1,keepdims=True))
    main()
