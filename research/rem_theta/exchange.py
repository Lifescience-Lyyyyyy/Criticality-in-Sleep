"""Exploratory swap of first-date and later order, with delete-one refits."""
import numpy as np
import pandas as pd
from evaluate import KEY, forecast


def gain(feature, outcome, omit):
    use = outcome[outcome.index.get_level_values(0)!=omit]
    y = use.groupby("animal").mean()
    i = y.index.get_indexer(use.index.get_level_values(0))
    err = {}
    for col in ("observed","equal"):
        x = feature.loc[y.index,col].to_numpy()[None,:]
        base,dx,beta = forecast(x,y.to_numpy())
        err[col] = abs(use-(base+beta[0]*dx[0])[i]).groupby("animal").mean()
    control = abs(use-base[i]).groupby("animal").mean().mean()
    effect = err["observed"]-err["equal"]
    return dict(base=control,full=err["observed"].mean(),balanced=err["equal"].mean(),
                gain=effect.mean(),scaled=effect.mean()/control,wins=int((effect>1e-12).sum()))


def run():
    t = pd.read_csv("criticality.csv").query("area=='CA3' and signal in ('raw','residual')")
    results = []
    for name,z in t.groupby("signal"):
        blocks = {}
        for label,order,history in [("five",5,"measured"),("embedded",10,"continued"),("ten",10,"measured")]:
            q = z[(z.order==order)&(z.history==history)].groupby(KEY+["kind"]).W.mean().unstack()
            first = q.groupby("animal").head(1)
            blocks[label] = first.droplevel("date"),q.drop(first.index).observed
        for src,(first,_) in blocks.items():
            for target,(_,future) in blocks.items():
                for omit in ["none",*first.index]:
                    results.append(dict(signal=name,source=src,target=target,omit=omit,**gain(first,future,omit)))
    q = pd.DataFrame(results)
    q.to_csv("swaps.csv",index=False)
    for name,z in q.groupby("signal"):
        full = z[z.omit=="none"].pivot(index="source",columns="target",values="gain")
        print(name,full.round(5))
        d = z[(z.omit!="none")&(z.source==z.target)].pivot(index="omit",columns="target",values="gain")
        print("reversals",sum((d.five>0)&(d.ten<0)))
    print("power remaining")
    p = pd.read_csv("power.csv").pivot(index="area",columns="signal",values="band")
    print(p.div(p.raw,axis=0))


if __name__=="__main__":
    run()
