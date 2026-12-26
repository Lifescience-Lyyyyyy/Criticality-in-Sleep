"""Matched six-unit spectra and exchanges of firing rate, residual power and sharing."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from factor import read,digest,STATES,phase,adjusted,population,gamma,factors,correlation

BANDS={"slow":slice(1,11),"fast":slice(11,41),"upper":slice(41,251)}
KEY=["group","animal","date","asset","extra"]


def divide(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)


def tilt(power):
    return np.log(power[11:41].sum(0)/power[1:11].sum(0))


def held_out(x,z):
    # Real slope per unit and band, swapped odd/even folds of late blocks.
    error=np.zeros(x.shape[-1])
    for use in (np.arange(len(x))%2==0,np.arange(len(x))%2==1):
        cross=(x[~use]*z[~use].conj()).real.sum((0,1))
        slope=divide(cross,(abs(z[~use])**2).sum((0,1)))
        error+=(abs(x[use]-z[use]*slope)**2).sum((0,1))
    den=(abs(x)**2).sum((0,1))
    return divide(den-error,den),den


def parts(z,r,seconds,shank):
    a=z.reshape(len(z),-1,25*seconds,len(r))
    f=np.fft.rfft((a-a.mean(2,keepdims=True)).reshape(z.shape),axis=1)/500
    f[:,0]=0
    own=(abs(f)**2).mean(0)
    base,G=factors(z,seconds)
    assert np.allclose(own.mean(1),base)
    h=np.zeros_like(own)
    row={}
    if len(np.unique(shank))>1:
        pool=shank[:,None]!=shank[None,:]
        ref=f@(pool/pool.sum(0))
        for band,b in BANDS.items():
            score,w=held_out(f[:,b],ref[:,b])
            shift,_=held_out(f[:,b],np.roll(ref[:,b],len(f)//2,axis=0))
            assert score.max()<1
            h[b]=np.maximum(0,score)
            for key,s in (("signed",score),("kept",h[b.start]),("shifted",shift),
                          ("null",np.maximum(0,shift))):
                row[band+"_"+key]=np.average(s,weights=w)
    residual=divide(own,r)*(1-h)
    return residual,h,G,row


def features(x):
    # Same population mean and frequency indices as dg_decoupling/factor.py.
    f=np.fft.rfft(x.mean(2),axis=1)
    r=x.mean((0,1))
    own=(abs(np.fft.rfft(x,axis=1))**2).mean(0)
    return dict(tilt=tilt((abs(f)**2).mean(0)),log_rate=np.log(25*r.mean()),
                equal=tilt(divide(own,r).mean(1)),weighted=tilt(own.mean(1)))


def run():
    rows,diagnostics,design,inputs=[],[],[],[]
    for q in read("cohort"):
        if q["reason"]!="pass":continue
        meta={k:q[k] for k in KEY}
        with np.load(q["asset"]+".npz") as data:
            x,field=data["DG"],data["field"]
        assert digest(x)==q["DG"] and digest(field)==q["field"]
        r=x[:,20:].mean((1,2))
        active=(r>0).all(0)
        shank=np.array(q["shank"])
        z=[]
        for i,state in enumerate(STATES[:2]):
            rows.append(dict(meta,state=state,**features(x[i,:20])))
            z.append(adjusted(x[i],phase(field[i]))[20:])
        obs=[population(t,6).mean(0) for t in z]
        for index,sec in enumerate((5,2),1):
            d,h,g,info=map(list,zip(*(parts(z[i],r[i],sec,shank) for i in range(2))))
            for i in range(2):
                off=r[i]==0
                d[i][:,off]=d[1-i][:,off]
                h[i][:,off]=h[1-i][:,off]
            shared=[g[i][:,None]/(1-h[i]) for i in range(2)]
            for i,state in enumerate(STATES[:2]):
                diagnostics.append(dict(meta,state=state,seconds=sec,units=len(shank),
                    active=int(active.sum()),silent=int(sum(r[i]==0)),mean_hz=r[i].mean()*25,
                    residual_tilt=tilt(d[i][:,active].mean(1)),
                    auto_tilt=tilt((d[i]/(1-h[i])*r[i]).mean(1)),**info[i]))
            choices=product(range(2),repeat=3) if q["group"]!="single" else [(0,0,0),(1,1,1)]
            for a,b,c in choices:
                mix="".join("WN"[i] for i in (a,b,c))
                power=(r[a]*d[b]*shared[c]).mean(1)
                vec=correlation(power,np.ones_like(power),20)
                if a==b==c:
                    assert np.allclose(vec,gamma(obs[a][index],20)[:15],atol=1e-11,rtol=0)
                for p,t in ((5,10),(12,15)):
                    k="spect"+str(len(inputs))
                    design.append(dict(meta,id=k,seconds=sec,mix=mix,log_ratio=tilt(power)))
                    inputs.append(dict(id=k,bins=10000,width_ms=40,gamma=vec.tolist(),order=p,
                        alternate_order=t,residual_5=None,residual_10=None,residual_12=None,residual_15=None))
    for name,data in [("early",rows),("diagnostics",diagnostics),("design",design)]:
        df=pd.DataFrame(data)
        assert np.isfinite(df[df.group!="single"].select_dtypes("number")).all().all()
        df.to_csv(name+".csv",index=False)
    inputs.extend(dict(v,id="check_"+v["id"]) for v in read("decouple")[:8])
    Path("spectra.json").write_text(json.dumps(inputs,allow_nan=False,separators=(",",":"))+"\n")
    print("Reconstructed all observed 15-lag vectors",len(rows),"file states",2*len(inputs),"fits")


if __name__=="__main__":
    run()
