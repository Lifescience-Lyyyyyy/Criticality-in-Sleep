"""Post-score check of signed power errors, with no refitting."""
import pandas as pd
import numpy as np
from joint import marginal,predicted,covariance,AREAS,GRID,kernels,read
from spectra import label,BAND

if __name__=="__main__":
    pars=pd.read_csv("parameters.csv").query("model=='lag'").set_index(["test","state"])
    base=pd.read_csv("weights.csv").query("model=='gain'").set_index(["test","state","area"])
    rows=[]
    for r in read("verified"):
        if r["sample"]=="reserve":
            continue
        key=r["animal"],r["state"]
        q=pars.loc[key]
        j,=np.flatnonzero((GRID==[q.tau_DG,q.tau_CA3,q.lag_s]).all(axis=1))
        with np.load("spec_"+r["asset"]+"_"+r["key"]+".npz") as z:
            def add(area,part,obs,pred):
                rows.append(dict(label(r),area=area,part=part,observed=obs,predicted=pred,bias=pred-obs))
            for a in AREAS:
                p=base.loc[key+(a,)]
                def band(c):
                    return 2*marginal(c)[3:].sum()
                pair=covariance(p,np.inf)
                new=predicted(p,q["tau_"+a],q[a[0]],np.inf)
                add(a,"shared",2*z[a+"_pair"][BAND].sum(),band(new))
                add(a,"private",2*(z[a+"_auto"]-z[a+"_pair"])[BAND].sum(),band(covariance(p,1)-pair))
            add("DG_CA3","cospectrum",2*z["cross"][BAND].real.sum(),2*q.X*kernels()[j,2,3:].real.sum())
    keys=["sample","state","area","part"]
    d=pd.DataFrame(rows)
    g=d.groupby(keys+["animal"])[["observed","predicted","bias"]].mean()
    g.to_csv("bias_animals.csv")
    t=g.groupby(keys).mean()
    t["positive"]=(g.bias>0).groupby(keys).sum()
    t.to_csv("bias.csv")
    print(t.round(6).to_string())
