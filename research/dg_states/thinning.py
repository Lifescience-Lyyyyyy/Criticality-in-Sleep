"""Exploratory control for DG firing rate differences and state-dependent measurement noise."""
import numpy as np
import pandas as pd
from scipy.signal import hilbert,sosfiltfilt
from markers import STATES,KEY
from reference import groups,band,project,cosine,CUT
from segments import phase,regress,read,digest
from scorelag import flips


def adjusted(x,ph,j):
    return np.concatenate([regress(v,w,np.arange(len(v))%2==1)
                           for v,w in ((x[:j],ph[:j]),(x[j:],ph[j:]))])


def run():
    rng = np.random.default_rng(51227)
    rows = []
    df = pd.read_csv("states.csv").query("area=='DG'")
    units = pd.read_csv("units.csv").query("clean and area=='DG'")
    meta = {(q["asset"],q["state"]):q for q in read("sessions")}
    for uid,q in df.groupby("asset"):
        masks = groups(units[units.asset==uid].shank.to_numpy())
        samples = []
        with np.load(uid+".npz") as f:
            for i,s in enumerate(STATES):
                r = meta[uid,s]
                assert all(digest(f[a][i])==r[a] for a in ("DG","CA3","field"))
                ix = np.argsort(r["starts"])
                n = len(ix)
                j = (n+1)//2
                field = f["field"][i][ix]
                ph = phase(field)
                amp = abs(hilbert(sosfiltfilt(CUT,field,padlen=1250),axis=1))
                ref = band(amp.reshape(n,500,50).mean(2))
                other = adjusted(f["CA3"][i][ix].astype(float),ph,j)
                X = np.stack([ref/ref[:j].std(),band(other.mean(2))],axis=2)
                raw = f["DG"][i][ix]
                spikes = []
                for y in (raw[:j],raw[j:]):
                    v = y.reshape(-1,y.shape[-1])
                    spikes.extend(np.repeat(np.arange(len(v)),h) for h in v.T)
                samples.append((ph,X,spikes))
        counts = np.array([[len(t) for t in part[2]] for part in samples])
        common = counts.min(0)
        for i,(ph,X,spikes) in enumerate(samples):
            keep = []
            for _ in range(32):
                x = np.zeros((500*n,raw.shape[2]))
                for k,(z,m) in enumerate(zip(spikes,common)):
                    a,b = divmod(k,raw.shape[2])
                    v = np.bincount(rng.choice(z,m,replace=False),minlength=(n-j if a else j)*500)
                    x[a*j*500:a*j*500+len(v),b] = v
                assert np.array_equal(np.r_[x[:j*500].sum(0),x[j*500:].sum(0)],common)
                u = adjusted(x.reshape(raw.shape),ph,j)
                a,b = [project(X,band(u[:,:,idx].mean(2)),j)[0] for idx in masks]
                if min(np.linalg.norm(a),np.linalg.norm(b))>1e-12:
                    keep.append(cosine(a,b))
            assert keep
            rows.append(dict(asset=uid,state=STATES[i],animal=r["animal"],date=q.date.iloc[0],
                        valid=len(keep),before=counts[i].sum(),after=common.sum(),residual=np.mean(keep)))
    t = pd.DataFrame(rows)
    t.to_csv("thinning.csv",index=False)
    s = t.groupby(KEY+["state"]).residual.mean().groupby(["animal","state"]).mean().unstack()
    print("draws",t.valid.sum(),"fraction",t.after.sum()/t.before.sum())
    print(s.round(5))
    print(s.mean())
    for a,b in [("NREM","WAKE"),("REM","WAKE"),("NREM","REM")]:
        v = s[a]-s[b]
        print(a,b,v.mean(),(v>0).sum(),flips(v))


if __name__=="__main__":
    run()
