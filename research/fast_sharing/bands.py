"""DG–CA3 cross-band correlations and private residual autocorrelation."""
import numpy as np
import pandas as pd
from recover import read,AREAS,digest
from spectra import label,pair_power,T
from dynamics import covariance,projection
from assess import flip

BANDS={"fast":slice(11,81),"lower":slice(11,41),"upper":slice(41,81),
       "bridge":slice(4,11),"rhythm":slice(81,201)}
RANGES={"short":slice(1,3),"mid":slice(3,11),"long":slice(11,51)}
WEIGHTS=pd.read_csv("weights.csv").query("model=='gain'").set_index(["test","state","area"])


def acf(c):
    v=projection(T)@c
    return v/v[0]


def correlations(x,y):
    xy=np.mean(x.conj()*y,axis=0).real
    null=np.mean(x.conj()*np.roll(y,len(y)//2,axis=0),axis=0).real
    vx,vy=[np.mean(abs(z)**2,axis=0) for z in (x,y)]
    for b in BANDS.values():
        n=np.sqrt(vx[b].sum()*vy[b].sum())
        yield xy[b].sum()/n,null[b].sum()/n


def report(rows,name,keys,target,primary):
    d=pd.DataFrame(rows)
    d.to_csv(name+".csv",index=False)
    a=d.groupby(keys+["animal"]).mean(numeric_only=True)
    a.to_csv(name+"_animals.csv")
    out=[]
    for k,g in a.groupby(keys):
        v=g[target].values
        out.append(dict(zip(keys,k),**g.mean().to_dict(),n=len(g),positive=sum(v>0),p_flip=flip(v)))
    s=pd.DataFrame(out)
    q=s.query(primary).sort_values("p_flip")
    s.loc[q.index,"holm"]=np.minimum(1,np.maximum.accumulate(q.p_flip.values*np.arange(len(q),0,-1)))
    s.to_csv(name+"_summary.csv",index=False)
    print(s.loc[q.index].round(5).to_string(index=False))


if __name__=="__main__":
    rates,history=[],[]
    units=pd.read_csv("units.csv").query("clean")
    for r in read("verified"):
        uid=r["asset"]
        row=label(r)
        file=uid+"_"+r["key"]+".npz"
        raw,group,hann,spec={},{},{},{}
        with np.load(file) as z:
            for a in AREAS:
                assert digest(z[a])==r[a]
                df=units[(units.asset==uid)&(units.area==a)]
                p=WEIGHTS.loc[r["animal"],r["state"],a]
                old=acf(covariance(p,1)-covariance(p,np.inf))
                for cut in ("clean","strict"):
                    mask=df[cut].values
                    sh=df.shank.values[mask]
                    x=z[a][:,:,mask].astype(float)
                    u,c,g,_=pair_power(x,sh)
                    raw[cut,a]=g
                    h=T*np.fft.irfft(u-c)
                    assert np.isclose(h[0],1.)
                    for lag,b in RANGES.items():
                        history.append(dict(row,area=a,cut=cut,lag=lag,observed=h[b].mean(),
                            prior=old[b].mean(),bias=(old[b]-h[b]).mean()))
                    if cut=="clean":
                        spec[a]=np.stack([u-c,c])
                        x-=x.mean(axis=1,keepdims=True)
                        hann[a]=np.fft.rfft(x.mean(2)*np.hanning(T),axis=1)
                        group[a]={i:np.fft.rfft(x[:,:,sh==i].mean(2),axis=1) for i in np.unique(sh)}
        cross=(raw["clean","DG"].conj()*raw["clean","CA3"]).mean(0)
        np.savez("target_"+file,**spec,cross=cross)
        for cut in ["clean","strict","hann","across"]:
            if cut=="across":
                pairs=[(x,y) for i,x in group["DG"].items() for j,y in group["CA3"].items() if i!=j]
                if not pairs:
                    continue
            elif cut=="hann":
                pairs=[(hann["DG"],hann["CA3"])]
            else:
                pairs=[(raw[cut,"DG"],raw[cut,"CA3"])]
            v=np.mean([list(correlations(x,y)) for x,y in pairs],axis=0)
            for name,(aligned,shifted) in zip(BANDS,v):
                rates.append(dict(row,cut=cut,band=name,aligned=aligned,shifted=shifted,net=aligned-shifted))
    report(rates,"sharing",["sample","state","cut","band"],"net",
           "sample=='paired' and cut=='clean' and band=='fast'")
    report(history,"memory",["sample","state","area","cut","lag"],"bias",
           "sample=='paired' and cut=='clean' and lag=='mid'")
