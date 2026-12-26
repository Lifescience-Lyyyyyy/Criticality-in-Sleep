"""Within-recording state comparisons and inputs for the delayed distance estimator."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.signal import hilbert,sosfiltfilt
from reference import band,groups,project,cosine,balance,CUT
from segments import phase,regress,population,gamma,read,digest
from scorelag import flips
from recoverstates import STATES, REGIONS

KEY = ["animal","date"]
MAIN = [("NREM","WAKE"),("REM","WAKE"),("REM","NREM")]


def early_marker(pool,X,j):
    # Early predictors cannot use late samples or late regression coefficients.
    residual = []
    for z in pool:
        v = np.empty_like(z[:j])
        for test in (np.arange(j)%2==0,np.arange(j)%2==1):
            ix = np.argsort(test)
            v[ix[test[ix]]] = project(X[ix],z[ix],int((~test).sum()))[0]
        residual.append(v)
    return cosine(*residual), 1-sum(np.sum(x*x) for x in residual)/sum(np.sum(x[:j]**2) for x in pool)


def measure(x,peer,sh,ref,j):
    pool = [band(x[:,:,ix].mean(2)) for ix in groups(sh)]
    y = band(peer.mean(2))
    out = dict(raw=cosine(*(u[j:] for u in pool)),early_raw=cosine(*(u[:j] for u in pool)))
    for label,inputs in [("amp",[ref]),("peer",[y]),("both",[ref,y])]:
        X = np.stack(inputs,axis=2)
        a,b = [project(X,u,j)[0] for u in pool]
        out[label] = cosine(a,b)
    out["shift"] = cosine(a,np.roll(b,len(b)//2,axis=0))
    out["net"] = out["both"]-out["shift"]
    out["marker"],out["r2"] = early_marker(pool,X,j)
    return out


def tests(t):
    x = t.groupby(["area","state",*KEY]).mean(numeric_only=True).groupby(["area","state","animal"]).mean()
    x.to_csv("animals.csv")
    print(x.groupby(["area","state"]).mean()[["both","net","unfiltered_peer","marker"]].round(4))
    rows = []
    for kind,d in [("DG",x.loc["DG"]),("CA3",x.loc["CA3"])]:
        for measure in ("both","raw","net","unfiltered_both","unfiltered_peer","marker"):
            for a,b in MAIN:
                v = d.loc[a,measure]-d.loc[b,measure]
                assert len(v)==7 and np.isfinite(v).all()
                omit = (v.sum()-v)/6
                rows.append(dict(area=kind,measure=measure,a=a,b=b,diff=v.mean(),positive=sum(v>0),
                             lo=omit.min(),hi=omit.max(),p=flips(v)))
    q = pd.DataFrame(rows)
    main = q.query("area=='DG' and measure=='both'").sort_values("p")
    q.loc[main.index,"holm"] = np.minimum(1,np.maximum.accumulate(main.p.values*np.arange(3,0,-1)))
    print(q.loc[main.index].round(5))
    q.to_csv("effects.csv",index=False)


def run():
    rng = np.random.default_rng(501220)
    units = pd.read_csv("units.csv").query("clean")
    date = pd.read_csv("profiles.csv").drop_duplicates("asset").set_index("asset").date
    old = pd.read_csv("shanks.csv").set_index(["asset","area"])
    data = read("sessions")
    rows,pairs,inputs,design = [],[],[],[]
    for r in data:
        s,uid = r["state"],r["asset"]
        if s not in STATES:
            continue
        i,n = STATES.index(s),r["blocks"]
        j = (n+1)//2
        ix = np.argsort(r["starts"])
        meta = dict(state=s,asset=uid,date=date[uid],animal=r["animal"])
        with np.load(uid+".npz") as f:
            assert all(digest(f[k][i])==r[k] for k in (*REGIONS,"field"))
            assert np.array_equal(f["starts"][i],r["starts"])
            field = f["field"][i][ix]
            ph = phase(field)
            amp = abs(hilbert(sosfiltfilt(CUT,field,padlen=1250),axis=1))
            ref = band(amp.reshape(n,500,50).mean(2))
            ref /= ref[:j].std()
            raw = {a:f[a][i][ix].astype(float) for a in REGIONS}
        x = {a:np.concatenate([regress(v[h],ph[h],np.arange(len(h))%2==1)
                               for h in np.array_split(np.arange(n),2)]) for a,v in raw.items()}
        mask = units[units.asset==uid]
        match = balance(x,ref,j,mask,rng)
        if match:
            pairs.append(dict(meta,**match))
        for a,b in (REGIONS,REGIONS[::-1]):
            sh = mask[mask.area==a].shank.to_numpy()
            if len(np.unique(sh))<2:
                continue
            z = measure(x[a],x[b],sh,ref,j)
            check = measure(raw[a],raw[b],sh,ref,j)
            y = x[a][:j].mean(2)
            power = (np.abs(np.fft.rfft(y,axis=1))**2).mean(0)
            z.update(unfiltered_both=check["both"],unfiltered_peer=check["peer"],
                     log_hz=np.log(raw[a][:j].mean()/.04),log_units=np.log(len(sh)),
                     fraction=power[1:11].sum()/(power[1:-1].sum()+.5*power[-1]))
            if s=="REM" and not uid.startswith("a7cc12a4"):
                v = old.loc[uid,a]
                assert np.allclose([z[k] for k in ("raw","amp","peer","both","shift")],
                         [v.raw,v.envelope,v.peer,v.both,v.misaligned],atol=1e-10,rtol=0)
            rows.append(dict(meta,area=a,**z))
        held = population(x["DG"][j:],r["m"]).mean(0)
        for h,sec in enumerate((5,2),1):
            g = gamma(held[h],n-j)[:15]
            assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
            for p,q in [(5,10),(12,15)]:
                key = "state"+str(len(inputs))
                design.append(dict(meta,id=key,seconds=sec,order=p,alternate=q,blocks=n-j))
                inputs.append(dict(id=key,bins=(n-j)*500,width_ms=40,gamma=g.tolist(),
                    order=p,alternate_order=q,residual_5=None,residual_10=None,
                    residual_12=None,residual_15=None))
    t = pd.DataFrame(rows)
    assert len(t)==114 and len(pairs)==54 and len(inputs)==240 and t[t.area=="DG"].animal.nunique()==7
    assert np.isfinite(t.select_dtypes("number")).all().all()
    t.to_csv("states.csv",index=False)
    pd.DataFrame(pairs).to_csv("matchedstates.csv",index=False)
    tests(t)
    cut = t[(t.area=="DG")&~t.asset.str.startswith("a7cc12a4")]
    v = cut.groupby(["state","animal"]).both.mean().unstack()
    v.to_csv("without_short.csv")
    inputs.extend(dict(q,id="verify_"+q["id"]) for q in read("memory")[:8])
    pd.DataFrame(design).to_csv("targets.csv",index=False)
    Path("states.json").write_text(json.dumps(inputs,allow_nan=False,separators=(",",":"))+"\n")
    print(len(inputs)*2,"fits including anchors")


if __name__=="__main__":
    run()
