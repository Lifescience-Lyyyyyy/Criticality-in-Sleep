"""Score predictions after MATLAB. No estimator fitting takes place here."""
import csv
import json
from pathlib import Path
from itertools import product

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE/"results"
O = HERE.parent/"off_memory/results"
T = HERE.parent/"synchrony_persistence/results"
REGIONS = ("V1","PoSub","CA1")
STATES = ("Wake","NREM","REM")
COLD = ("state_mean","baseline4","feedback","template","factorized")
WARM = ("total","within","split","no_own","no_cross","no_between")
PAIRS = ((1,0),(1,2),(0,2))


def table(name, rows):
    with (R/(name+".csv")).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:None if isinstance(v,float) and np.isnan(v) else v for k,v in row.items()})


def load(file):
    return json.loads(file.read_bytes())


def fits(file):
    with file.open() as f:
        return {(r["id"],int(r["order"])):float(r["d2"]) for r in csv.DictReader(f) if r["d2"]}


def inputs():
    units = {(r["region"],r["subject"],r["state"]):r for r in load(R/"components.json")}
    off = {r["id"]:np.array(r["gamma"])*r["bins"]/(r["bins"]-1) for r in load(O/"off.json")}
    subjects = {g:sorted(s for h,s,t in units if g==h and t=="Wake") for g in REGIONS}
    dist = fits(O/"off_fits.csv")
    dist.update(fits(R/"parts_fits.csv"))
    dist.update(fits(T/"recovery_fits.csv"))
    curves = {(r["model"],r["region"],r["subject"],r["state"]):r for r in load(R/"parts.json")}
    for r in load(T/"recovery.json"):
        if r["mode"]=="external":
            curves[r["model"],r["region"],"all",r["magnitude"]] = r
    assert len(curves)==396 and len(units)==90
    return units,off,subjects,dist,curves


def evaluate():
    units,off,subjects,dist,curves = inputs()
    summaries,contrasts,errors,diagnostics = [],[],{},[]
    for p in (5,10):
        truth = {g:np.array([[dist[units[g,s,t]["id"],p] for t in STATES] for s in subjects[g]])
                 for g in REGIONS}
        for g in REGIONS:
            obs = truth[g]
            n = len(obs)
            acf = np.array([[off[units[g,s,t]["id"]] for t in STATES] for s in subjects[g]])
            direct = np.mean([truth[h].mean(0) for h in REGIONS if h!=g],axis=0)
            for model in COLD+WARM:
                pred = obs.copy()
                rho = np.full_like(acf,np.nan)
                first = int(model in WARM)
                for i,s in enumerate(subjects[g]):
                    for j in range(first,3):
                        if model=="state_mean":
                            pred[i,j] = direct[j]
                        else:
                            row = curves[model,g,s if first else "all",STATES[j]]
                            pred[i,j] = dist[row["id"],p]
                            rho[i,j] = row["gamma"]
                err = abs(pred-obs)
                meta = dict(order=p,region=g,model=model,n=n)
                for j in range(first,3):
                    gap = rho[:,j]-acf[:,j]
                    summaries.append(dict(**meta,state=STATES[j],obs=obs[:,j].mean(),
                                          pred=pred[:,j].mean(),mae=err[:,j].mean(),
                                          lag_mae=abs(gap).mean(),bias200=gap[:,4].mean()))
                for a,b in PAIRS:
                    actual = (obs[:,a]-obs[:,b]).mean()
                    estimate = (pred[:,a]-pred[:,b]).mean()
                    contrasts.append(dict(**meta,contrast=STATES[a]+"-"+STATES[b],
                                          obs=actual,pred=estimate,relative=abs(estimate/actual-1),
                                          direction=int(actual*estimate>0)))
                for start in range(first,2):
                    errors[p,g,model,start] = err[:,start:].mean(1)
            if p==5:
                diagnostics.extend(check_terms(g,subjects,units,curves))
    table("state_scores",summaries)
    table("contrasts",contrasts)
    table("diagnostics",diagnostics)
    table("paired",paired(errors))
    table("contributions",contributions(units,subjects))
    table("scores",grouped(summaries,contrasts))


def paired(errors):
    # The same session/animal draw is used for both sleep states and both models.
    rng = np.random.default_rng(312)
    rows = []
    comparisons = [(0,"factorized","template")]
    comparisons += [(1,"split",m) for m in ("within","total","template","state_mean","no_own","no_cross","no_between")]
    for p in (5,10):
        for start,a,b in comparisons:
            means,boot = [],[]
            for g in REGIONS:
                delta = errors[p,g,a,start]-errors[p,g,b,start]
                means.append(delta.mean())
                boot.append(rng.choice(delta,(5000,len(delta))).mean(1))
            lo,hi = np.quantile(np.mean(boot,0),[.025,.975])
            rows.append(dict(order=p,change=a+"-"+b,**dict(zip(REGIONS,means)),
                             delta=np.mean(means),low=lo,high=hi))
    return rows

def grouped(summaries,contrasts):
    rows = []
    for p,task in product((5,10),("three","sleep")):
        for model in (COLD if task=="three" else COLD+WARM):
            st = [r for r in summaries if r["model"]==model and r["order"]==p
                  and (task=="three" or r["state"]!="Wake")]
            region = {g:np.mean([r["mae"] for r in st if r["region"]==g]) for g in REGIONS}
            # Contrasts for cold models always use their predicted Wake, even in this table.
            diffs = [r for r in contrasts if r["model"]==model and r["order"]==p
                     and r["contrast"].startswith("NREM")]
            assert len(diffs)==6 and len(st)==(9 if task=="three" else 6)
            rows.append(dict(order=p,task=task,model=model,**region,
                             mae=np.mean(list(region.values())),
                             lag_mae=np.mean([r["lag_mae"] for r in st]),
                             max_bias200=max(abs(r["bias200"]) for r in st),
                             direction=sum(r["direction"] for r in diffs),
                             within25=sum(r["relative"]<=.25 for r in diffs)))
    return rows


def check_terms(g,subjects,units,curves):
    """Locate errors in the observed additive moments, separately from the d2 score."""
    def data(h,t):
        rows = [units[h,s,t] for s in subjects[h]]
        return np.array([[r["own"],r["cross"],[r["between"]]*11] for r in rows])
    def reference(t):
        return np.mean([data(h,t).mean(0) for h in REGIONS if h!=g],0)
    offset = data(g,"Wake")[:,:,1:]-reference("Wake")[:,1:]
    rows = []
    for t in STATES:
        obs = data(g,t)
        mean = reference(t)[:,1:]
        if t!="Wake":
            coef = np.array(curves["split",g,subjects[g][0],t]["gains"])
            pred = mean+coef[:,None]*offset
            np.testing.assert_allclose(pred.sum(1),[curves["split",g,s,t]["gamma"] for s in subjects[g]])
        for j,term in enumerate(("own","cross","between")):
            x = obs[:,j]
            rows.append(dict(region=g,state=t,term=term,share=x[:,0].mean(),
                             normalized200=np.mean(x[:,5]/x[:,0]) if j<2 else 1.,
                             mean200=x[:,5].mean(),gain=coef[j] if t!="Wake" else None,
                             template_mae=abs(mean[j]-x[:,1:]).mean(),
                             split_mae=abs(pred[:,j]-x[:,1:]).mean() if t!="Wake" else None))
    return rows


def contributions(units, subjects):
    """Post-hoc attribution of the 200 ms correlation difference, not of d2."""
    rows = []
    rng = np.random.default_rng(715)
    for g in REGIONS:
        def term(s,t):
            r = units[g,s,t]
            return np.array([r["own"][5],r["cross"][5],r["between"]])
        for t in ("Wake","REM"):
            diff = np.array([term(s,t)-term(s,"NREM") for s in subjects[g]])
            draws = diff[rng.integers(len(diff),size=(5000,len(diff)))].mean(1)
            for name,v,d in zip(("own","cross","between","sum","cross_minus_own"),
                                [*diff.T,diff.sum(1),diff[:,1]-diff[:,0]],
                                [*draws.T,draws.sum(1),draws[:,1]-draws[:,0]]):
                lo,hi = np.quantile(d,[.025,.975])
                rows.append(dict(region=g,contrast=t+"-NREM",term=name,n=len(v),
                                 positive=sum(v>0),mean=v.mean(),low=lo,high=hi))
    return rows

if __name__=="__main__":
    evaluate()
