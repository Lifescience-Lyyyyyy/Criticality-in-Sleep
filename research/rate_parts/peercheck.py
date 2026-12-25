"""Direct disjoint-unit subtraction on exactly the original half-population splits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from held import SEED,split,controls,moment,AREAS,STATES,gamma


def build():
    # controls() advances the original phase-surrogate RNG stream for exact replay.
    rng=np.random.default_rng(SEED)
    data=[]
    for row in json.load(open("annotations.json")):
        u=row["animal"]
        day=row["day"]
        h=row["m"]//2
        with np.load(day+"_"+u+".npz") as f:
            for state in STATES:
                halves=[]
                whole=[]
                for area in AREAS:
                    z=f[area+"_"+state]
                    a=split(z,h,rng)
                    controls(a,rng)
                    halves.append(a)
                    v=z.reshape(len(z),10,-1).mean(-1)*8
                    whole.append(v-v.mean(1,keepdims=True))
                if state!="NREM":continue
                for j,area in enumerate(AREAS):
                    y=halves[j]
                    def avg(x):return x.reshape(*x.shape[:-1],10,50).mean(-1)
                    t=avg(y)
                    same=t[:,::-1]
                    assert np.isclose(t.std(),same.std())
                    # Sign and size of the external coefficient are trained on other animals.
                    all_other=np.broadcast_to(whole[1-j],t.shape)
                    half_other=avg(halves[1-j])
                    q=np.stack([t,same,all_other,half_other],axis=-1)
                    sd=q.reshape(-1,4).std(0)
                    q=q/sd
                    c=q.reshape(-1,4)
                    data.append((dict(day=day,animal=u,state=state,area=area),y,sd[0],q,(c.T@c)/len(c)))
    return data


def work():
    old={r["id"]:r["gamma"] for r in json.load(open("held.json"))}
    data=build()
    rows=[]
    info=[]
    for key,y,scale,x,c in data:
        train=[a[-1] for a in data if a[0]["area"]==key["area"] and a[0]["day"]=="first"
               and a[0]["animal"]!=key["animal"]]
        assert len(train)==6
        tr=np.mean(train,axis=0)
        uid="_".join(key[k] for k in ["day","animal","state","area"])
        n=y.shape[2]
        item=dict(**key,blocks=n)
        def add(mode,cov):
            g=gamma(cov,n)
            if mode in ("base","data2"):
                assert np.max(abs(g-old[uid+"_"+mode]))<1.e-10
            assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
            rows.append(dict(**key,id=uid+"_"+mode,mode=mode,bins=n*500,width_ms=40,gamma=g.tolist(),
                             order=5,alternate_order=10,residual_5=None,residual_10=None))
        def spectrum(v):return moment(abs(np.fft.rfft(v))**2)
        add("base",spectrum(y))
        original=y-scale*np.repeat(x[...,0],50,axis=-1)
        add("data2",spectrum(original))
        pred={}
        for name,cols in [("local",[1]),("other",[2]),("joint",[1,2]),("matched",[3]),("equal",[1,3])]:
            beta=np.linalg.solve(tr[np.ix_(cols,cols)],tr[cols,0])
            p=scale*(x[...,cols]@beta)
            pred[name]=p
            e=y-np.repeat(p,50,axis=-1)
            a=e.reshape(*e.shape[:-1],10,50)
            assert np.allclose((a-a.mean(-1,keepdims=True)).reshape(e.shape),original)
            add(name,spectrum(e))
            item[name]=1-np.mean((scale*x[...,0]-p)**2)/scale**2
        # Keep the external fit intact and mismatch only the additional predictor.
        e=np.fft.rfft(y-np.repeat(pred["other"],50,axis=-1))
        z=np.fft.rfft(np.repeat(pred["joint"]-pred["other"],50,axis=-1))
        offset=(z.sum(2,keepdims=True)-z)/(n-1)
        add("wrong",moment(abs(e)**2+abs(z)**2-2*(e.conj()*offset).real))
        item["peer_gain"]=item["joint"]-item["other"]
        item["other_gain"]=item["joint"]-item["local"]
        info.append(item)
    t=pd.DataFrame(info)
    assert len(rows)==len({r["id"] for r in rows})==224
    print("Replayed 56 held endpoints",len(rows),"curves")
    print(t.groupby(["day","area"]).mean(numeric_only=True).round(5).to_string())
    print(t.groupby(["day","area"]).peer_gain.agg(lambda s:(s>0).sum()))
    t.to_csv("peer_rates.csv",index=False,float_format="%.12g")
    Path("peercheck.json").write_text(json.dumps(rows,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    work()
