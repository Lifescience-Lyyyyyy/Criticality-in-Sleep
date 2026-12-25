"""Check pinned MATLAB results and tabulate paired factorial effects and transfer."""
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE/"results"
O = HERE.parent/"off_memory/results"
sys.path.insert(0,str(HERE.parent/"method_extension"))
from audit import table, verified

B = (1,4,16,64)
T = (60,150,400,1200)
ORDERS = (5,10)
STATES = ("Wake","NREM","REM")
REGIONS = ("V1","PoSub","CA1")
MODELS = ("single","mixture")
PAIRS = (("NREM","Wake"),("NREM","REM"),("Wake","REM"))


def fits(batch, archive):
    if archive:
        verified(batch,Path(archive),R)
    doc = json.loads((R/f"{batch}.json").read_bytes())
    with (R/f"{batch}_fits.csv").open() as f:
        values = {(r["id"],int(r["order"])):float(r["d2"]) for r in csv.DictReader(f) if r["d2"]}
    assert len(values)==2*len(doc)
    return doc,values


def stats(x):
    x=np.asarray(x)
    lo,hi=np.quantile(np.random.default_rng(215).choice(x,(5000,len(x))).mean(1),[.025,.975])
    return dict(mean=x.mean(),low=lo,high=hi,negative=sum(x<0),n=len(x))


def factorial(archive):
    rows,values=fits("factor",archive)
    cells,effects=[],[]
    for p in ORDERS:
        distance={}
        for b,t in product(B,T):
            samples=sorted((r for r in rows if r["group"]=="trial" and r["size"]==b and r["tau"]==t),
                           key=lambda r:int(r["sample"]))
            assert [int(r["sample"]) for r in samples]==list(range(30700,30716))
            x=np.array([values[r["id"],p] for r in samples])
            distance[b,t]=x
            control=values[f"matched_{b}_{t}",p]
            assert abs(control-values[f"matched_4_{t}",p])<1e-8
            cells.append(dict(order=p,size=b,tau=t,exact=values[f"exact_{b}_{t}",p],
                              matched=control,fano=np.mean([r["fano"] for r in samples]),**stats(x)))
        for t in T:
            effects.append(dict(order=p,change="64-1",fixed=t,
                                **stats(distance[64,t]-distance[1,t])))
        for b in B:
            effects.append(dict(order=p,change="1200-60",fixed=b,
                                **stats(distance[b,1200]-distance[b,60])))
        interaction=(distance[64,1200]-distance[1,1200])-(distance[64,60]-distance[1,60])
        effects.append(dict(order=p,change="interaction",fixed="",**stats(interaction)))
        print("AR",p,"means by group size / columns = persistence (ms)")
        print(np.round([[distance[b,t].mean() for t in T] for b in B],4))
    table("grid.csv",cells,R)
    table("effects.csv",effects,R)

def transfer(batch,archive):
    rows,values=fits("transfer",archive if batch=="transfer" else None)
    family=MODELS
    if batch=="recovery":
        more,extra=fits(batch,archive)
        rows.extend(more)
        values.update(extra)
        family+=("baseline4","feedback")
    with (O/"off_fits.csv").open() as f:
        old={(r["id"],int(r["order"])):float(r["d2"]) for r in csv.DictReader(f) if r["d2"]}
    actual={(r["region"],r["subject"],r["magnitude"]):r for r in rows if r["mode"]=="joint"}
    subjects={g:sorted(s for a,s,t in actual if a==g and t=="Wake") for g in REGIONS}
    models={(r["model"],r["region"],r["subject"],r["magnitude"],r["kernel"]):r
            for r in rows if r["mode"] in ("loo","external","swap")}
    shifted={r["original"]:r for r in rows if r["mode"]=="separate"}
    alignment,rot_summary=[],[]
    for g,p,t in product(REGIONS,ORDERS,STATES):
        group=[]
        for sub in subjects[g]:
            x=actual[g,sub,t]
            uid=x["original"]
            joint=values["joint_"+uid,p]
            separate=values["separate_"+uid,p]
            # Recover the normalized cross-unit covariance from the two shift controls.
            share=x["share"]
            assert share>0
            scale=x["bins"]/(x["bins"]-1)
            rest=scale*shifted[uid]["gamma"][4]
            cross=(scale*x["gamma"][4]-(1-share)*rest)/share
            group.append(dict(region=g,order=p,state=t,subject=sub,share=share,fano=x["fano"],
                              cross200=cross,rest200=rest,
                              observed=old[uid,p],joint=joint,separate=separate,
                              delta=separate-joint,boundary=joint-old[uid,p]))
        alignment.extend(group)
        gap=stats([r["cross200"]-r["rest200"] for r in group])
        rot_summary.append(dict(region=g,order=p,state=t,share=np.mean([r["share"] for r in group]),
                           cross200=np.mean([r["cross200"] for r in group]),
                           rest200=np.mean([r["rest200"] for r in group]),
                           gap200=gap["mean"],gap_low=gap["low"],gap_high=gap["high"],
                           **stats([r["delta"] for r in group])))
    table("alignment.csv",alignment,R)
    table("alignment_summary.csv",rot_summary,R)
    print("Max circular boundary effect",max(abs(x["boundary"]) for x in alignment))
    predictions,scores,contrasts=[],[],[]
    for g,p,method,mode in product(REGIONS,ORDERS,family,("loo","external")):
        meta=dict(region=g,order=p,model=method,mode=mode)
        group={}
        for sub in subjects[g]:
            for state in STATES:
                target=sub if mode=="loo" else "other"
                x=models[method,g,target,state,state]
                ref=actual[g,sub,state]
                train=([g] if mode=="loo" else [k for k in REGIONS if k!=g])
                means={s:np.mean([np.mean([old[actual[k,i,s]["original"],p] for i in subjects[k]
                                          if not (k==g and i==sub)]) for k in train]) for s in STATES}
                prediction=dict(**meta,subject=sub,state=state,amplitude=x["amplitude"],shape=x["parameter"],
                                rho200_obs=ref["original_rho200"],rho200_pred=x["gamma"][4],
                                observed=old[ref["original"],p],predicted=values[x["id"],p],
                                state_mean=means[state],blind=np.mean(list(means.values())))
                group[sub,state]=prediction
                predictions.append(prediction)
        scores.append(dict(**meta,n=len(subjects[g]),
            mae=np.mean([abs(x["predicted"]-x["observed"]) for x in group.values()]),
            state_mae=np.mean([abs(x["state_mean"]-x["observed"]) for x in group.values()]),
            blind_mae=np.mean([abs(x["blind"]-x["observed"]) for x in group.values()]),
            rho200_mae=np.mean([abs(np.mean([group[i,t]["rho200_pred"]-group[i,t]["rho200_obs"]
                                         for i in subjects[g]])) for t in STATES]),
            rho200_max_bias=max(abs(np.mean([group[i,t]["rho200_pred"]-group[i,t]["rho200_obs"]
                                              for i in subjects[g]])) for t in STATES)))
        for a,b in PAIRS:
            obs,pred=([group[i,a][metric]-group[i,b][metric] for i in subjects[g]]
                      for metric in ("observed","predicted"))
            contrasts.append(dict(**meta,contrast=a+"-"+b,n=len(obs),obs=np.mean(obs),pred=np.mean(pred),
                         same_sign=int(sum(np.sign(obs)==np.sign(pred))),
                         rel_error=abs(np.mean(pred)-np.mean(obs))/abs(np.mean(obs))))
    table("predictions.csv",predictions,R)
    table("scores.csv",scores,R)
    table("contrasts.csv",contrasts,R)

    swaps=[]
    for g,p,m,(a,b) in product(REGIONS,ORDERS,MODELS,PAIRS):
        def estimate(s,t):
            return values[models[m,g,"all",s,t]["id"],p]
        base=estimate(b,b)
        target=estimate(a,a)
        mag=((estimate(a,b)-base)+(target-estimate(b,a)))/2
        shape=((estimate(b,a)-base)+(target-estimate(a,b)))/2
        assert abs(target-base-mag-shape)<1e-10
        swaps.append(dict(region=g,order=p,model=m,contrast=a+"-"+b,
                          total=target-base,amplitude=mag,persistence=shape))
    table("swaps.csv",swaps,R)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("batch",choices=["factor","transfer","recovery"])
    cli.add_argument("artifact",nargs="?")
    args=cli.parse_args()
    if args.batch=="factor":
        factorial(args.artifact)
    else:
        transfer(args.batch,args.artifact)
