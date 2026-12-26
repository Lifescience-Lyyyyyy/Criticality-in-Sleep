"""Exploratory independence check. Estimate all reference slopes anew on late blocks."""
import numpy as np
import pandas as pd
from itertools import permutations
from scipy.signal import hilbert,sosfiltfilt
from reference import band,groups,CUT
from markers import STATES,early_marker,KEY
from segments import phase,regress,read,digest
from scorelag import flips


def run():
    units = pd.read_csv("units.csv").query("clean and area=='DG'")
    d = pd.read_csv("states.csv").query("area=='DG'").copy()
    rows = []
    for r in read("sessions"):
        if r["state"] not in STATES:
            continue
        uid = r["asset"]
        i = STATES.index(r["state"])
        with np.load(uid+".npz") as f:
            assert all(digest(f[k][i])==r[k] for k in ("DG","CA3","field"))
            ix = np.array_split(np.argsort(r["starts"]),2)[1]
            n = len(ix)
            field = f["field"][i][ix]
            ph = phase(field)
            y,b = [regress(f[a][i][ix].astype(float),ph,np.arange(n)%2==1) for a in ("DG","CA3")]
            amp = abs(hilbert(sosfiltfilt(CUT,field,padlen=1250),axis=1))
            v = band(amp.reshape(n,500,50).mean(2))
            X = np.stack([v/v.std(),band(b.mean(2))],axis=2)
            g = groups(units[units.asset==uid].shank.to_numpy())
            value,_ = early_marker([band(y[:,:,h].mean(2)) for h in g],X,n)
            rows.append(dict(asset=uid,state=r["state"],independent=value))
    m = d.merge(pd.DataFrame(rows),on=["asset","state"],validate="one_to_one")
    t = m.groupby(["state",*KEY])[["marker","both","independent"]].mean()
    assert len(t)==57
    t.to_csv("independent.csv")
    stats = []
    for state in STATES:
        x = t.loc[state]
        u = x.groupby("animal").mean()
        v = x.independent
        g = v.groupby("animal")
        mean = (g.mean().sum()-g.mean())/6
        baseline = abs(v-mean.reindex(v.index,level=0)).groupby("animal").mean()
        mae = abs(v-x.marker).groupby("animal").mean()
        a = g.first().to_numpy()
        days = [v.loc[i].to_numpy()[1:] for i in u.index]
        later = np.array([z.mean() for z in days])
        ref = (later.sum()-later)/6
        loss = np.array([abs(z[:,None]-a).mean(0) for z in days])
        base = np.array([abs(z-r).mean() for z,r in zip(days,ref)])
        err = np.diag(loss)
        perm = np.array(list(permutations(range(7))))
        null = loss[np.arange(7),perm].mean(1)
        stats.append(dict(state=state,mean=v.groupby("animal").mean().mean(),
            r=u.marker.corr(u.independent),same=mae.mean(),other=baseline.mean(),
            wins=sum(mae<baseline),first=err.mean(),future_ref=base.mean(),
            future_wins=sum(err<base),tail=np.mean(null<=null[0]+1e-12)))
    results = pd.DataFrame(stats)
    results.to_csv("repeatability.csv",index=False)
    print(results.round(6).to_string(index=False))
    q = t.groupby(["state","animal"]).independent.mean().unstack("state")
    a = q.NREM-q.WAKE
    print("late NREM-wake",a.mean(),(a>0).sum(),flips(a))


if __name__=="__main__":
    run()
