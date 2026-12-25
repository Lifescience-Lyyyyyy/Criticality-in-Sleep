"""Paired animal contrasts of cloud fits. No imputation or pooling of repeated dates."""
from itertools import permutations, product
from pathlib import Path
import json

import numpy as np
import pandas as pd

FACTORS = ("theta","slow","alignment")
CELLS = ["DG_NREM","DG_REM","CA3_NREM","CA3_REM"]
CUBE = [f"{m:03b}" for m in range(8)]


def allocate(y):
    """Columns are changes under each of the 8 masks, ordered 000,...,111."""
    out = np.zeros((len(y),3))
    for order in permutations(range(3)):
        prev = 0
        for j in order:
            nxt = prev | (4>>j)
            out[:,j] += (y[:,nxt]-y[:,prev])/6
            prev = nxt
    assert np.allclose(out.sum(1),y[:,7]-y[:,0])
    return out


def contrasts(v):
    dg,ca = v[1]-v[0],v[3]-v[2]
    return dict(NREM=v[0]-v[2],REM=v[1]-v[3],DG=dg,CA3=ca,D=dg-ca)


def measure():
    df = pd.DataFrame(json.load(open("dg.json"))).set_index("id")
    fits = pd.read_csv("dg_fits.csv").pivot(index="id",columns="order",values="d2")
    assert len(df)==len(fits)==560 and set(df.index)==set(fits.index)
    g = np.stack(df.gamma)/(1-1/df.bins.to_numpy()[:,None])
    df["rebound"] = g[:,2]-g[:,1]
    df["rho200"] = g[:,4]
    df["AR5"],df["AR10"] = fits[5],fits[10]
    df["cell"] = df.area+"_"+df.state
    rows, curves = [], []
    for day, source in [("first","pair"),("repeat","repeat")]:
        old = pd.read_csv(source+"_fits.csv").pivot(index="id",columns="order",values="d2")
        for subject, group in df[df.day==day].groupby("animal"):
            keys = [subject+"_"+c+"_matched" for c in CELLS]
            for metric in ["AR5","AR10","rebound","rho200"]:
                mat = group.pivot(index="cell",columns="mask",values=metric).loc[CELLS]
                if metric.startswith("AR"):
                    mat["original"] = old.loc[keys,int(metric[2:])].values
                rec = dict(day=day,animal=subject,metric=metric)
                for label, vals in contrasts(mat.to_numpy()).items():
                    curves.append(dict(**rec,target=label,**dict(zip(mat.columns,vals))))
                y = mat[CUBE].to_numpy()
                if not np.isfinite(y).all():
                    continue
                values = np.c_[y[:,7],y[:,0],allocate(y)]
                for label,v in contrasts(values).items():
                    rows.append(dict(**rec,target=label,total=v[0],residual=v[1],**dict(zip(FACTORS,v[2:]))))
    return pd.DataFrame(rows),pd.DataFrame(curves)


def inference(effects):
    q = effects.query("day=='first' and metric=='AR5' and target=='D'")
    assert len(q)>0
    signs = np.array(list(product([-1,1],repeat=len(q))))
    tests = []
    for term in FACTORS:
        y = q[term].to_numpy()
        p = np.mean(abs(signs@y)>=abs(y.sum())-1.e-12)
        tests.append(dict(term=term,n=len(y),mean=y.mean(),positive=int((y>0).sum()),p=p))
    tests.sort(key=lambda t:t["p"])
    high = 0
    for i,t in enumerate(tests):
        high = max(high,(3-i)*t["p"])
        t["holm"] = min(1.,high)
    return pd.DataFrame(tests)


def controls(curves):
    rows = []
    for (day,metric), d in curves[curves.target=="D"].groupby(["day","metric"]):
        for label,key in [("noncircular","original"),("no_theta","011"),("no_slow","101"),
                          ("no_alignment","110"),("no_6_9","narrow"),("no_coherent","uncoupled")]:
            q = d[["111",key]].dropna()
            if q.empty:
                continue
            before,after = q["111"].mean(),q[key].mean()
            if key=="original":
                assert np.sign(before)==np.sign(after)
            rows.append(dict(day=day,metric=metric,control=label,n=len(q),full=before,after=after,
                             change=before-after,positive=int((q["111"]>q[key]).sum())))
    return pd.DataFrame(rows)



def spectrum_summary():
    d = pd.read_csv("spectra.csv")
    cols = ["peak_hz","peak_5ms","theta","slow","theta_5ms","theta_without_C","slow_without_C",
            "dc","variance_cross","coherence_theta","coherence_slow","aligned_across"]
    stats = d.groupby(["day","area","state"])[cols].mean().reset_index()
    for day,g in d.groupby("day"):
        delta = g.pivot(index="animal",columns=["area","state"],values=["theta","slow","theta_5ms","coherence_theta"])
        for var in ["theta","slow","theta_5ms"]:
            y = delta[var]
            diff = (y["DG"]["REM"]-y["CA3"]["REM"])-(y["DG"]["NREM"]-y["CA3"]["NREM"])
            print(day,var,round(diff.mean(),5),"positive",int((diff>0).sum()))
    return stats

if __name__=="__main__":
    # Only theta and alignment jointly contribute in this toy game.
    assert np.allclose(allocate(np.array([[0,0,0,0,0,2,0,2]])),[[1,0,1]])
    effects, curves = measure()
    drop = controls(curves)
    tests = inference(effects)
    summary = effects.groupby(["day","metric","target"])[["total","residual",*FACTORS]].mean()
    summary["n"] = effects.groupby(["day","metric","target"]).size()
    summary = summary.reset_index()
    print(summary.query("target=='D'").round(5).to_string(index=False))
    print(tests.to_string(index=False))
    print(drop[drop.metric.str.startswith("AR")].round(5).to_string(index=False))
    for name,t in [("effects",effects),("contrasts",curves),("summary",summary),("controls",drop),("tests",tests),("spectral_means",spectrum_summary())]:
        t.to_csv(name+".csv",index=False,float_format="%.11g")
