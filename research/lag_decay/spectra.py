"""Band-limited cofluctuations and response timing. All series stay in Colab."""
from pathlib import Path
import numpy as np
import pandas as pd
from recover import read,digest,AREAS

T=500
BAND=slice(4,11)
F=np.arange(4,11)/20
DELAY=np.arange(-5,6)/5
ROT=np.exp(2j*np.pi*DELAY[:,None]*F)


def label(r):
    return {k:r[k] for k in ("asset","sample","animal","state","day")}


def pair_power(x,h):
    # Normalization gives power per frequency, before doubling interior frequencies.
    n,t,k=x.shape
    z=np.fft.rfft(x-x.mean(1,keepdims=True),axis=1)/t
    avg=z.mean(2)
    auto=np.mean(abs(z)**2,axis=(0,2))
    pair=(k*np.mean(abs(avg)**2,axis=0)-auto)/(k-1)
    scale=np.fft.irfft(auto-pair)[0]*T
    assert scale>0
    across=np.nan
    if len(np.unique(h))>1:
        sums=abs(avg[:,BAND]*k)**2
        count=k*k
        for u in np.unique(h):
            sums-=abs(z[:,BAND,:][:,:,h==u].sum(2))**2
            count-=np.sum(h==u)**2
        across=2*sums.sum()/n/count/scale
    return auto/scale,pair/scale,avg/np.sqrt(scale),across


def corr(x,y):
    return np.mean(x.conj()*y,axis=0)/np.sqrt(np.mean(abs(x)**2,axis=0).sum()*np.mean(abs(y)**2,axis=0).sum())


def taper(x):
    x=x[:,10:-10]
    a=(x-x.mean(1,keepdims=True))*np.hanning(x.shape[1])
    return np.fft.rfft(a,n=100)[:,BAND]


def timing(x,y,row):
    z=corr(x,y)
    aligned=(ROT@z).real
    k=aligned.argmax()
    null=corr(x,np.roll(y,len(y)//2,axis=0))
    half=[]
    for sub in np.array_split(np.arange(len(y)),2):
        half.append(DELAY[(ROT@corr(x[sub],y[sub])).real.argmax()])
    return dict(row,lag=DELAY[k],zero=aligned[5],peak=aligned[k],shift=null.sum().real,
                first=half[0],second=half[1],plus=aligned[7],minus=aligned[3],**{
                    "c"+str(j):v for j,v in enumerate(aligned)})


def summarize(data):
    d=pd.DataFrame(data)
    d.to_csv("timing.csv",index=False)
    keys=["sample","state","link"]
    t=d.groupby(keys+["animal"]).mean(numeric_only=True)
    cols=["c"+str(i) for i in range(11)]
    results=[]
    for key,g in t.groupby(keys):
        sample,state,link=key
        ref="reserve" if state=="NREM" else "paired"
        train=t.loc[ref,state,link][cols]
        for index,row in g.iterrows():
            animal=index[-1]
            tr=train.drop(index=animal)
            assert len(tr)==6
            j=tr.mean().values.argmax()
            results.append(dict(zip(keys,key),animal=animal,train_lag=DELAY[j],
                own_lag=DELAY[row[cols].values.argmax()],gain=row[cols[j]]-row.zero,zero=row.zero,
                shift=row["shift"],net=row.zero-row["shift"],asym=row.plus-row.minus))
    out=pd.DataFrame(results)
    out.to_csv("timing_animals.csv",index=False)
    s=out.groupby(keys).mean(numeric_only=True)
    s["peak_s"]=[DELAY[g[cols].mean().values.argmax()] for _,g in t.groupby(keys)]
    s["later"]=out.assign(later=out.own_lag>0).groupby(keys).later.sum()
    s["agree"]=d.assign(agree=(d["first"]-d.second).abs()<=.20001).groupby(keys+["animal"]).agree.mean().groupby(keys).mean()
    s.to_csv("timing_summary.csv")
    print(s.query("link=='DG_CA3'").round(4).to_string())


def main():
    rng=np.random.default_rng(482)
    toy=np.fft.rfft(rng.normal(size=(12,T)))[:,BAND]
    assert timing(toy,toy*ROT[3],{})["lag"]==.4
    units=pd.read_csv("units.csv")
    times,power=[],[]
    for r in read("verified"):
        uid=r["asset"]
        row=label(r)
        result={}
        with np.load(uid+"_"+r["key"]+".npz") as z:
            assert digest(z["abslog"])==r["envelope"] and digest(z["ratio"])==r["ratio"]
            for cut in ["clean","strict"]:
                avg,rate={},{}
                for a in AREAS:
                    df=units[(units.asset==uid)&(units.area==a)&units.clean]
                    assert digest(z[a])==r[a] and len(df)==r[a+"_n"]
                    mask=df[cut].values
                    assert mask.sum()>=2
                    x=z[a][:,:,mask].astype(float)
                    u,c,avg[a],off=pair_power(x,df.shank.values[mask])
                    v=2*c[BAND].sum()
                    power.append(dict(row,area=a,cut=cut,auto=2*u[BAND].sum(),shared=v,across=off,
                                      fraction=(r["m"]-1)*v/(2*u[BAND].sum()+(r["m"]-1)*v)))
                    if cut=="clean":
                        result[a+"_auto"]=u
                        result[a+"_pair"]=c
                        rate[a]=taper(x.mean(2).reshape(len(x),100,5).mean(2))
                times.append(timing(avg["DG"][:,BAND],avg["CA3"][:,BAND],
                                    dict(row,link="DG_CA3" if cut=="clean" else "strict")))
                if cut=="clean":
                    result["cross"]=(avg["DG"].conj()*avg["CA3"]).mean(0)
                    for ref in ["abslog","ratio"]:
                        for a in AREAS:
                            times.append(timing(taper(z[ref]),rate[a],dict(row,link=ref+"_"+a)))
        np.savez("spec_"+uid+"_"+r["key"]+".npz",**result)
    p=pd.DataFrame(power)
    p.to_csv("power.csv",index=False)
    key=["sample","state","cut","area"]
    g=p.groupby(key+["animal"]).mean(numeric_only=True)
    g.to_csv("power_animals.csv")
    g.groupby(key).mean().to_csv("power_summary.csv")
    summarize(times)


if __name__=="__main__":
    main()
