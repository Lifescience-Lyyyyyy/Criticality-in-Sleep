"""Exploratory theta-envelope and disjoint-shank checks, no distance fitting."""
import numpy as np
import pandas as pd
from scipy.signal import hilbert,sosfiltfilt
from partition import CUT
from segments import read,phase,regress,digest
from scorelag import animals,flips

REGIONS = ("CA3","DG")


def band(x):
    # Centre 18 seconds, frequencies 1/18 through 9/18 Hz, real Fourier coordinates.
    z = np.fft.rfft(x[:,25:-25],axis=1)[:,1:10]
    return np.concatenate([z.real,z.imag],axis=1)


def project(x,y,j):
    w = np.linalg.lstsq(x[:j].reshape(-1,x.shape[2]),y[:j].reshape(-1),rcond=None)[0]
    return y[j:]-x[j:]@w,w


def cosine(x,y):
    return np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y))


def groups(shank):
    labels,count = np.unique(shank,return_counts=True)
    which = np.zeros(len(shank),int)
    size = np.zeros(2,int)
    for k in np.argsort(-count):
        i = size.argmin()
        which[shank==labels[k]] = i
        size[i] += count[k]
    return [np.flatnonzero(which==i) for i in [0,1]]


def balance(raw,ref,j,units,rng):
    ix = {}
    for a in REGIONS:
        sh = units[units.area==a].shank.to_numpy()
        if len(np.unique(sh))<2:
            return
        ix[a] = groups(sh)
    size = min(len(v) for q in ix.values() for v in q)
    assert size>0
    trials = []
    for _ in range(32):
        v = {a:[band(raw[a][:,:,rng.choice(h,size,replace=False)].mean(2)) for h in ix[a]]
             for a in REGIONS}
        row = {}
        for a,b in (REGIONS,REGIONS[::-1]):
            X = np.stack([ref,(v[b][0]+v[b][1])/2],axis=2)
            u,w = [project(X,z,j)[0] for z in v[a]]
            if min(np.linalg.norm(u),np.linalg.norm(w))<1e-12:
                break
            row[a] = cosine(u,w)
            row[a+"_net"] = row[a]-cosine(u,np.roll(w,len(w)//2,axis=0))
        else:
            trials.append(row)
    assert trials
    return dict(size=size,valid=len(trials),**pd.DataFrame(trials).mean().to_dict())


def run():
    rng = np.random.default_rng(501220)
    balanced = []
    units = pd.read_csv("units.csv").query("clean")
    refs = {q["asset"]:q for q in read("verified") if q["state"]=="REM"}
    gains,shanks,shared = [],[],[]
    for r in pd.read_csv("profiles.csv").drop_duplicates("asset").itertuples():
        key = dict(animal=r.animal,date=r.date,asset=r.asset)
        with np.load(r.asset+".npz") as f:
            assert all(digest(f[k])==refs[r.asset][k] for k in (*REGIONS,"field"))
            ix = np.argsort(f["starts"])
            j = (len(ix)+1)//2
            field = f["field"][ix]
            theta = phase(field)
            amp = abs(hilbert(sosfiltfilt(CUT,field,padlen=1250),axis=1))
            ref = band(amp.reshape(len(ix),500,50).mean(2))
            ref /= ref[:j].std()
            raw = {}
            for a in REGIONS:
                u = f[a][ix].astype(float)
                raw[a] = np.concatenate([regress(u[h],theta[h],np.arange(len(h))%2==1)
                                         for h in np.array_split(np.arange(len(ix)),2)])
        match = balance(raw,ref,j,units[units.asset==r.asset],rng)
        if match:
            balanced.append(dict(key,**match))
        total = {a:band(x.mean(2)) for a,x in raw.items()}
        residual = {}
        for a,b in (REGIONS,REGIONS[::-1]):
            y = total[a]
            e,w = project(ref[:,:,None],y,j)
            residual[a] = e
            shifted = y[j:]-w[0]*np.roll(ref[j:],len(e)//2,axis=0)
            base = np.sum(y[j:]**2)
            gains.append(dict(key,area=a,beta=w[0]/y[:j].std(),held=cosine(y[j:],ref[j:]),
                              improvement=1-np.sum(e*e)/base,shift=1-np.sum(shifted**2)/base))
            sh = units[(units.asset==r.asset)&(units.area==a)].shank.to_numpy()
            if len(np.unique(sh))<2:
                continue
            v = [band(raw[a][:,:,idx].mean(2)) for idx in groups(sh)]
            measures = dict(raw=cosine(*(z[j:] for z in v)))
            for name,inputs in [("envelope",[ref]),("peer",[total[b]]),("both",[ref,total[b]])]:
                X = np.stack(inputs,axis=2)
                x,y = [project(X,z,j)[0] for z in v]
                measures[name] = cosine(x,y)
            measures["misaligned"] = cosine(x,np.roll(y,len(x)//2,axis=0))
            shanks.append(dict(key,area=a,**measures))
        shared.append(dict(key,raw=cosine(*(v[j:] for v in total.values())),
                           residual=cosine(*residual.values())))
    bb = pd.DataFrame(balanced)
    assert len(bb)==18
    bb.to_csv("balanced.csv",index=False)
    means = bb.groupby(["animal","date"]).mean(numeric_only=True).groupby("animal").mean()
    print("valid draws",bb.valid.sum(),bb.valid.min())
    print("matched group sizes",bb["size"].min(),bb["size"].max())
    for k in ("","_net"):
        effect = means["DG"+k]-means["CA3"+k]
        print("balanced",k,means["CA3"+k].mean(),means["DG"+k].mean(),sum(effect>0),flips(effect))
    out = []
    for name,rows in [("envelope",gains),("shanks",shanks),("paired",shared)]:
        t = pd.DataFrame(rows)
        t.to_csv(name+".csv",index=False)
        if name=="paired":
            t["area"] = "pair"
        if name=="envelope":
            t["over_shift"] = t.improvement-t["shift"]
        if name=="shanks":
            t["over_shift"] = t.both-t.misaligned
        cols = list(t.select_dtypes("number"))
        s = animals(t,["area"],cols)
        for area,z in s.groupby(level="area"):
            for k in cols:
                v = z[k]
                out.append(dict(source=name,area=area,metric=k,mean=v.mean(),positive=sum(v>0),p=flips(v)))
    q = pd.DataFrame(out)
    q.to_csv("reference_summary.csv",index=False)
    print(q.round(5).to_string(index=False))


if __name__=="__main__":
    run()
