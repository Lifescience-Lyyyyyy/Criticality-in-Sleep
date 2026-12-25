"""Score the fixed forecasts. Run in the directory of the flat cloud inputs."""
import csv
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

from calibrate import REGIONS, STATES, panel


def fits(name):
    with open(name+"_fits.csv") as f:
        return {(r["id"],int(r["order"])):float(r["d2"]) for r in csv.DictReader(f) if r["d2"]}


def write(name,rows):
    with open(name+".csv","w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate():
    ids,data,keys = panel(Path("."))
    orig,fit = fits("off"),fits("ncal")
    meta = json.loads(Path("ncal.json").read_bytes())
    lookup = {(r["region"],tuple(r["cal"]),r["model"],r["state"]):r for r in meta}
    assert len(lookup)==540
    subject_rows,region_rows,limits,coverage = [],[],[],[]
    for p,k in product((5,10),(1,2)):
        obs = {g:np.array([[orig[keys[g,s,t],p] for t in STATES] for s in ids[g]]) for g in REGIONS}
        for g in REGIONS:
            n = len(ids[g])
            direct = np.mean([obs[h].mean(0) for h in REGIONS if h!=g],0)
            folds = list(combinations(ids[g],k))
            present = np.array([[s not in fold for s in ids[g]] for fold in folds])
            def get(cal,m,t):
                return lookup[g,cal,m,t]
            tests = [((),"base",t) for t in STATES]+[(None,"nrem",t) for t in STATES]+[(None,"rem","REM")]
            # A missing optimizer result removes that calibration fold from every arm.
            valid = np.array([all((get(sub if sub is not None else fold,m,t)["id"],p) in fit
                                  for sub,m,t in tests) for fold in folds])
            mask = present & valid[:,None]
            assert mask.any(0).all() and valid.mean()>=.95
            tag = dict(order=p,k=k,region=g)
            coverage.append(dict(**tag,planned=len(folds),valid=int(valid.sum()),tests=int(mask.sum()),
                                 min_folds_per_unit=min(mask.sum(0))))
            y,acf = {},{}
            for model,t in [(m,t) for m in ("base","nrem") for t in STATES]+[("rem","REM")]:
                rows = [get(() if model=="base" else fold,model,t) for fold in folds]
                y[model,t] = np.array([fit.get((r["id"],p),np.nan) for r in rows])
                acf[model,t] = np.array([r["gamma"] for r in rows])
            for j,t in enumerate(STATES):
                y["source_d2",t] = np.repeat(direct[j],len(folds))
                y["local_d2",t] = np.array([obs[g][~row,j].mean() for row in present])
            # For the contrast, REM-calibrator control uses NREM calibrators for its NREM side.
            for model in ("base","source_d2","local_d2","nrem","rem"):
                for j,t in enumerate((*STATES,"NREM-REM")):
                    if model=="rem" and j==0:
                        continue
                    if j<2:
                        pred = y[model,t]
                        true = obs[g][:,j]
                    else:
                        left = "nrem" if model=="rem" else model
                        pred = y[left,"NREM"]-y[model,"REM"]
                        true = obs[g][:,0]-obs[g][:,1]
                    def unit_means(x,keep=mask):
                        return np.where(keep,x,0).sum(0)/keep.sum(0)
                    details = dict(**tag,model=model,state=t)
                    loss = abs(pred[:,None]-true)
                    mae = unit_means(loss)
                    pmean = unit_means(pred[:,None])
                    for i,s in enumerate(ids[g]):
                        subject_rows.append(dict(**details,subject=s,n_cal=int(mask[:,i].sum()),
                                                 observed=true[i],predicted=pmean[i],mae=mae[i]))
                    lag,bias = None,None
                    if (model,t) in acf:
                        d = acf[model,t][:,None,:]-data[g][None,:,j,:]
                        lag = unit_means(abs(d).mean(2)).mean()
                        bias = unit_means(d[:,:,4]).mean()
                    region_rows.append(dict(**details,n=n,observed=true.mean(),predicted=pmean.mean(),
                                            mae=mae.mean(),lag_mae=lag,bias200=bias))
                    if k==2 and j<2 and model in ("base","nrem","rem"):
                        for i,s in enumerate(ids[g]):
                            # Discard the unit both from calibration and from testing.
                            retained = np.delete(mask & present[:,i,None],i,axis=1)
                            assert retained.any(0).all()
                            val = unit_means(np.delete(loss,i,axis=1),retained).mean()
                            limits.append(dict(**details,drop=s,mae=val))
    write("coverage",coverage)
    write("subjects",subject_rows)
    write("regional",region_rows)
    write("scores",summaries(region_rows,limits))
    write("geometry",geometry(data))
    write("features",features(data))


def summaries(regional,limits):
    ref = {(r["order"],r["k"],r["state"],r["region"]):r["mae"]
           for r in regional if r["model"]=="base"}
    drop = {(r["order"],r["state"],r["region"],r["drop"]):r["mae"]
            for r in limits if r["model"]=="base"}
    out = []
    group = lambda r:(r["order"],r["k"],r["state"],r["model"])
    for key in sorted(set(map(group,regional))):
        p,k,t,m = key
        block = [r for r in regional if group(r)==key]
        values = {r["region"]:r["mae"] for r in block}
        diff = {g:values[g]-ref[p,k,t,g] for g in REGIONS}
        delta = np.mean(list(diff.values()))
        mae = np.mean(list(values.values()))
        leave = []
        for r in limits:
            if group(r)==key:
                g = r["region"]
                d = r["mae"]-drop[p,t,g,r["drop"]]
                leave.append(delta+(d-diff[g])/3)
        has_curve = block[0]["lag_mae"] is not None
        out.append(dict(order=p,k=k,state=t,model=m,**values,mae=mae,change=delta,
                        reduction_pct=-100*delta/(mae-delta),improved=sum(d<0 for d in diff.values()),
                        lag_mae=np.mean([r["lag_mae"] for r in block]) if has_curve else None,
                        max_bias200=max(abs(r["bias200"]) for r in block) if has_curve else None,
                        drop_min=min(leave,default=None),drop_max=max(leave,default=None)))
    return out


def geometry(data):
    # Unbiased inner products of the two region contrasts, deleting same-unit products.
    rng = np.random.default_rng(9205)
    n = [len(data[g]) for g in REGIONS]
    both = np.concatenate(list(data.values()))
    ids = np.arange(len(both))
    assignments = np.stack([ids]+[rng.permutation(ids) for _ in range(5000)])
    means,noise = [],[]
    for block in np.split(assignments,np.cumsum(n)[:-1],axis=1):
        x = both[block]
        means.append(x.mean(1))
        x = x-means[-1][:,None]
        m = block.shape[1]
        noise.append(np.einsum("bisk,bitk->bst",x,x)/(m*(m-1)*10))
    pair = {}
    for i,j in combinations(range(3),2):
        d = means[i]-means[j]
        pair[REGIONS[i]+"-"+REGIONS[j]] = np.einsum("bsk,btk->bst",d,d)/10-noise[i]-noise[j]
    agg = np.mean(list(pair.values()),0)
    result = []
    for s,t in ((0,0),(1,1),(0,1)):
        v = agg[:,s,t]
        result.append(dict(metric=STATES[s]+"_"+STATES[t],estimate=v[0],
                           **{k:a[0,s,t] for k,a in pair.items()},
                           p=(1+sum(v[1:]>=v[0]))/len(v)))
    bound = 0.
    for i,r in enumerate(sorted(result,key=lambda r:r["p"])):
        bound = max(bound,min(1.,r["p"]*(3-i)))
        r["holm"] = bound
    return result


def features(data):
    out = []
    for g,x in data.items():
        for j,t in enumerate(STATES):
            y = x[:,j]
            for name,v in (("rho40",y[:,0]),("rho200",y[:,4]),("rebound",y[:,2]-y[:,1])):
                out.append(dict(region=g,state=t,feature=name,n=len(v),mean=v.mean(),
                                sd=v.std(ddof=1),positive=sum(v>0)))
    return out


if __name__=="__main__":
    evaluate()
