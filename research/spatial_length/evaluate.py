"""Score held-out mice only after audit of the pinned MATLAB run."""
import numpy as np
import pandas as pd
from spatial import describe

MODELS=["gain","flat","step","space","fixed","shared"]


def endpoints(x):
    keys=["day","animal","asset","order","kind","area","state"]
    y=x.pivot(index=keys,columns="seconds",values="d2").reset_index()
    y["W"]=y[2]-y[20]
    y["early"]=y[5]-y[20]
    y["late"]=y[2]-y[5]
    assert not y.W.isna().any()
    assert np.allclose((y.early+y.late).dropna(),y.loc[y.early.notna(),"W"])
    out=[]
    for metric in ("W","early","late"):
        q=y.pivot(index=keys[:-2],columns=["area","state"],values=metric)
        d,c,r=q["DG","NREM"],q["CA3","NREM"],q["CA3","REM"]
        for term,v in dict(G=d-c,I=r-c,DG_NREM=d,CA3_NREM=c,CA3_REM=r,G_REM=q["DG","REM"]-r).items():
            out.append(v.dropna().rename("value").reset_index().assign(term=term,part=metric))
    results=pd.concat(out,ignore_index=True)
    results["date"]=np.where(results.day=="other","other","paired")
    return results


if __name__=="__main__":
    v=pd.read_csv("tetrad_animals.csv")
    t=v.melt(id_vars=["window","cut","animal"],value_vars=["CA3_effect","DG_effect"],var_name="area")
    out=describe(t,["window","cut","area"]).drop(columns="dates")
    influence=[]
    for key,g in t.groupby(["window","cut","area"]):
        a=g.value.values
        loo=(a.sum()-a)/(len(a)-1)
        influence.append(dict(zip(["window","cut","area"],key),loo_min=loo.min(),loo_max=loo.max(),
                              omit_two_largest=np.sort(a)[:-2].mean()))
    out.merge(pd.DataFrame(influence)).to_csv("split_effects.csv",index=False)
    p=pd.read_csv("profile.csv").groupby("test").sse
    print("Training SSE range above minimum, %",((p.max()/p.min()-1)*100).round(5).to_list())
    transfer=pd.read_csv("transfer.csv")
    transfer["date"]=np.where(transfer.day=="other","other","paired")
    cols=["date","area","state","animal"]
    x=transfer.groupby(cols)[["step_mse","space_mse","zero_lag","predicted"]].mean()
    x.to_csv("transfer_animals.csv")
    print(x.groupby(cols[:-1]).mean().round(8).to_string())
    fits=pd.read_csv("space_fits.csv")
    assert fits.valid.all() and fits.d2.notna().all() and not fits.duplicated(["id","order"]).any()
    plan=pd.read_csv("schedule.csv")
    estimates=plan.merge(fits[["id","order","d2"]],on="id")
    assert len(estimates)==2*len(plan)
    v=endpoints(estimates)
    v.to_csv("endpoints.csv",index=False)
    group=["date","order","part","term"]
    per=v.groupby(group+["animal","kind"]).value.mean().unstack("kind").reset_index()
    per.to_csv("animals.csv",index=False)
    log=[]
    for key,g in per.groupby(group):
        for model in MODELS:
            diff=g[model]-g.clean
            assert diff.notna().all()
            log.append(dict(zip(group,key),model=model,n=len(g),observed=g.clean.mean(),predicted=g[model].mean(),
                            mae=abs(diff).mean(),wins_step=(abs(diff)<abs(g.step-g.clean)).sum(),
                            direction=(g[model]*g.clean>0).sum()))
    f=pd.DataFrame(log)
    f.to_csv("mae.csv",index=False)
    p=estimates.pivot(index=["day","animal","asset","order","area","state","seconds"],columns="kind",values="d2")
    err=p[MODELS].sub(p.clean,axis=0).abs()
    assert not err.isna().any().any()
    err=err.reset_index()
    err["date"]=np.where(err.day=="other","other","paired")
    a=err.groupby(["date","order","animal"])[MODELS].mean()
    a.to_csv("absolute.csv")
    print(a.groupby(["date","order"]).mean().round(5).to_string())
    print(f.query("date=='paired' and part=='W' and term in ['G','I']").round(5).to_string(index=False))
    # Compare only common recording sets for controls that require multiple shanks.
    e=v.query("part=='W'").pivot(index=["date","animal","asset","order","term"],columns="kind",values="value")
    paired=[]
    for name,left,right in [("primary","raw_matched","clean"),("strict","clean_matched","strict"),("shank","few","apart")]:
        h=e[[left,right]].dropna().reset_index().rename(columns={left:"before",right:"after"})
        paired.append(h.assign(test=name,value=h.after-h.before))
    deltas=pd.concat(paired,ignore_index=True)
    keys=["date","order","term","test"]
    summary=describe(deltas,keys)
    means=deltas.groupby(keys+["animal"])[["before","after"]].mean()
    means.to_csv("controls_by_mouse.csv")
    summary=summary.merge(means.groupby(keys).mean().reset_index(),on=keys)
    summary.to_csv("controls.csv",index=False)
    print(summary.query("date=='paired' and order==5 and term in ['G','I']").round(5).to_string(index=False))
