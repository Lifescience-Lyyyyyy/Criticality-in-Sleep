"""Colab CPU. Estimate from first sessions, freeze folds, project both windows."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from spectral import cov
from fetch import AREAS, STATES
from model import T, fit, moments


def curves(x,w):
    # Unordered average over distinct units and average auto minus that pair.
    n,t,k=x.shape
    y=x.reshape(n,t//w,w,k)
    z=np.fft.rfft((y-y.mean(2,keepdims=True)).reshape(n,t,k),axis=1)/t
    own=cov(np.mean(abs(z)**2,axis=(0,2)))
    avg=z.mean(2)
    pair=(k*cov(np.mean(abs(avg)**2,axis=0))-own)/(k-1)
    return (own-pair)[:65],pair[:65],avg


def read(r,state):
    with np.load(r["day"]+"_"+r["animal"]+".npz") as z:
        return {a:z[a+"_"+state].reshape(r["blocks"],T,8,-1).sum(2) for a in AREAS}


def train(rows):
    train20,control={},{}
    for r in rows:
        if r["day"]!="first":
            continue
        for s in STATES:
            x=read(r,s)
            curves20={a:curves(x[a],500) for a in AREAS}
            norm={a:curves20[a][0][0] for a in AREAS}
            z,y=[curves20[a][2] for a in AREAS]
            cross=cov(np.mean((z*y.conj()).real,axis=0))[:65]/np.sqrt(np.prod(list(norm.values())))
            for a in AREAS:
                d,c,_=curves20[a]
                train20[r["animal"],a,s]=np.stack([d/norm[a],c/norm[a],cross])
                for w in (500,50):
                    control[r["animal"],a,s,w]=np.stack(curves(x[a],w)[:2])[:,:11]/norm[a]
    return train20,control


def freeze(rows):
    data,control=train(rows)
    params,flex,report={},{},[]
    animals=sorted({r["animal"] for r in rows})
    for test in animals+["external"]:
        dev=[m for m in animals if m!=test]
        for s in STATES:
            for kind in ("full","tie_area","tie_state"):
                use=STATES if kind=="tie_state" else [s]
                target={}
                for a in AREAS:
                    areas=AREAS if kind=="tie_area" else [a]
                    target[a]=np.mean([data[m,i,j] for m in dev for i in areas for j in use],axis=0)
                fitted=fit(target)
                for a,(alpha,J,v) in fitted.items():
                    params[test,a,s,kind]=(alpha,J,v)
                    report.append(dict(test=test,training="|".join(dev),model=kind,state=s,area=a,
                                       memory=alpha,coupling=J,global_var=v))
            for a in AREAS:
                alpha,J,v=params[test,a,s,"full"]
                for kind,p in zip(("noA","noJ","noG"),[(0,J,v),(alpha,0,v),(alpha,J,0)]):
                    params[test,a,s,kind]=p
                for w in (500,50):
                    flex[test,a,s,w]=np.mean([control[m,a,s,w] for m in dev],axis=0)
    table=pd.DataFrame(report)
    table.to_csv("params.csv",index=False)
    print(table.query("test=='external' and model=='full'").drop(columns="training").to_string(index=False))
    return params,flex


def main():
    paired=json.load(open("sessions.json"))
    params,flex=freeze(paired)
    old={}
    for w,file,suffix in [(500,"dc.json","111"),(50,"drift.json","2")]:
        old[w]={r["id"].rsplit("_",1)[0]:r["gamma"] for r in json.load(open(file))
                if r["id"].endswith("_"+suffix)}
    archive,design,cache,errors=[],[],{},[]
    extra=[dict(r,day=r["ds"]) for r in json.load(open("external.json")) if r["blocks"]>=6]
    for r in paired+extra:
        day,mouse,n,m=r["day"],r["animal"],r["blocks"],r["m"]
        test=mouse if day in ("first","repeat") else "external"
        for s in STATES:
            if test=="external":
                with np.load(r["asset"]+".npz") as z:
                    assert hashlib.sha256(z[s].tobytes()).hexdigest()==r["arrays"][s]
                    x={r["area"]:z[s]}
            else:
                x=read(r,s)
            for a in x:
                prefix="_".join([day,mouse,a,s])
                for w in (500,50):
                    d,c,_=curves(x[a],w)
                    curves_by_kind={"obs":(d/m+c)[:11]}
                    for kind in ("full","noA","noJ","noG","tie_area","tie_state"):
                        A,C,_=moments(*params[test,a,s,kind],w)
                        curves_by_kind[kind]=(A/m+C)[:11]
                    A,C=flex[test,a,s,w]
                    curves_by_kind["kernel"]=A/m+C
                    for kind,curve in curves_by_kind.items():
                        g=curve[1:]/curve[0]*(1-1/(n*T))
                        if kind=="obs" and test!="external":
                            uid=prefix+("_m15" if w==500 else "_two")
                            errors.append(max(abs(g-old[w][prefix])))
                        else:
                            uid="q"+str(len(archive))
                        key=(n,g.tobytes())
                        if key not in cache:
                            assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
                            cache[key]=uid
                            archive.append(dict(id=uid,bins=n*T,width_ms=40,gamma=g.tolist(),
                                                order=5,alternate_order=10,residual_5=None,residual_10=None))
                        design.append(dict(id=cache[key],animal=mouse,day=day,asset=r["asset"],m=m,
                                           state=s,area=a,seconds=w//25,model=kind))
    assert len(errors)==112 and max(errors)<1e-9
    assert len(archive)==len(set(r["id"] for r in archive))
    print("replay",len(errors),max(errors),"rows",len(design),"unique",len(archive))
    pd.DataFrame(design).to_csv("design.csv",index=False)
    Path("triad.json").write_text(json.dumps(archive,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
