"""Compute held-out endpoints after MATLAB audit. Reuse the prior table definitions."""
from pathlib import Path
from hashlib import sha256
import json
import pandas as pd
import numpy as np
import evaluate

NAMES=["equal","gain","local","mean","old"]


def load():
    d=pd.read_csv("plan.csv",dtype={"day":str})
    fits=[]
    for name in ("triad","modes","gain"):
        rc=json.load(open(name+"_receipt.json"))
        assert rc["input_sha256"]==sha256(Path(name+".json").read_bytes()).hexdigest()
        f=pd.read_csv(name+"_fits.csv")
        assert rc["valid"]==rc["fits"]==len(f) and f.valid.all()
        fits.append(f.assign(source=name))
    x=d.merge(pd.concat(fits)[["id","source","order","d2"]],on=["id","source"])
    assert len(x)==2*len(d)
    return x.rename(columns={"d2":"distance"})


def main():
    evaluate.MODELS=["obs"]+NAMES
    # "other" has only NREM. No old three-parameter predictions exist for these dates.
    data=load()
    days=data.day!="other"
    full=evaluate.endpoints(data[days])
    other=data[~days]
    x=other.groupby(["animal","order","area","seconds","kind"]).distance.mean().unstack()
    for (p,a,w),q in full[(full.day=="first")&(full.state=="NREM")].groupby(["order","area","window"]):
        if w.isdigit() and a!="gap":
            for m in x.index.get_level_values("animal").unique():
                x.loc[(m,p,a,int(w)),"mean"]=q.loc[q.animal!=m,"obs"].mean()
    assert not x.isna().any().any()
    u=x.unstack("seconds")
    g={str(i):u.xs(i,level="seconds",axis=1) for i in (20,5,2)}
    g.update(shift=g["2"]-g["20"],early=g["5"]-g["20"],late=g["2"]-g["5"])
    v=pd.concat(g,names=["window"])
    gap=v.xs("DG",level="area")-v.xs("CA3",level="area")
    extra=pd.concat([v.reset_index(),gap.reset_index().assign(area="gap")]).assign(day="other",state="NREM")
    all_data=pd.concat([full,extra],ignore_index=True)
    all_data.to_csv("forecast.csv",index=False)
    keys=["day","order","area","state","window"]
    group=all_data.groupby(keys)
    tab=group[["obs"]+NAMES].mean()
    tab["n"]=group.size()
    for k in NAMES:
        d=all_data.assign(err=abs(all_data[k]-all_data.obs),sign=all_data[k]*all_data.obs>0)
        tab[k+"_mae"]=d.groupby(keys).err.mean()
        tab[k+"_sign"]=d.groupby(keys).sign.sum().where(tab[k].notna())
    tab.to_csv("effects.csv")
    # Is the CA3 tradeoff coming from the NREM or REM fit?
    ca=full[(full.area=="CA3")&(full.window=="shift")]
    q=ca.set_index(["day","animal","order","state"])
    held=q.xs("interaction",level="state")[["obs"]+NAMES].copy()
    for k in ("gain","local"):
        held[k+"_fixedREM"]=q.xs("REM",level="state").equal-q.xs("NREM",level="state")[k]
    held.to_csv("ca3.csv")
    mae=held.drop(columns="obs").sub(held.obs,axis=0).abs().groupby(["day","order"]).mean()
    mae.to_csv("ca3_mae.csv")
    print(mae.round(4).to_string())
    abs_data=all_data[(all_data.area!="gap")&(all_data.state!="interaction")&all_data.window.isin(["2","20"])]
    errors=abs_data[NAMES].sub(abs_data.obs,axis=0).abs()
    errors.groupby([abs_data.day,abs_data.order]).mean().to_csv("distance.csv")
    for p in (5,10):
        print(tab.loc[[(day,p,"gap","NREM","shift") for day in ["first","repeat","extra","other"]],
                      ["obs","equal","gain","local","mean_mae","equal_mae","gain_mae","local_mae"]].round(4))


if __name__=="__main__":
    main()
