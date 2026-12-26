"""Animal-level validation of delayed lags, ablations, and held-out multiorder d2."""
from itertools import permutations,product
import numpy as np
import pandas as pd

KEY = ["animal","date"]
MODELS = ["short","feedback","slow","both"]


def read(name):
    return pd.read_csv(name+".csv")


def animals(t,keys,cols):
    return t.groupby(keys+KEY)[cols].mean().groupby(keys+["animal"]).mean()


def flips(v):
    v = np.asarray(v)
    signs = np.array(list(product([-1,1],repeat=len(v))))
    return np.mean(abs(signs@v)>=abs(v.sum())-1e-14)


def evidence():
    pools = animals(read("pools"),["area"],["local","shift","over_shift"])
    pools.to_csv("pool_animals.csv")
    result = []
    for area,b in pools.groupby(level="area"):
        for column in pools:
            v = b[column]
            result.append(dict(area=area,metric=column,mean=v.mean(),positive=(v>0).sum(),
                               p=flips(v),low=(v.sum()-v.max())/6,high=(v.sum()-v.min())/6))
    pd.DataFrame(result).to_csv("pool_summary.csv",index=False)
    bias = read("bias")
    cols = list(bias.columns[5:])
    animals(bias,["area","seconds"],cols).groupby(level=[0,1]).mean().to_csv("bias_summary.csv")

    # Permute the correspondence between the two animal-specific profiles.
    d = read("lags").query("split=='chronological'")
    h = animals(d,["area","seconds","correction","lag"],["early","late"])
    h.groupby(level=[0,1,2,3]).mean().to_csv("shape.csv")
    result = []
    for (area,sec,name),q in h.groupby(level=[0,1,2]):
        a,b = [q[col].unstack("animal").values for col in ("early","late")]
        a,b = [v-v.mean(1,keepdims=True) for v in (a,b)]
        cross = a.T@b/len(a)
        perm = np.array(list(permutations(range(len(cross)))))
        stat = cross[np.arange(len(cross)),perm].sum(axis=1)/6
        result.append(dict(area=area,seconds=sec,correction=name,matched=stat[0],
                           count=sum(stat>=stat[0]-1e-14),tail=np.mean(stat>=stat[0]-1e-14)))
    pd.DataFrame(result).to_csv("identity.csv",index=False)


def factorial(t,keys,cols):
    out = []
    for label,q in t.groupby(level=keys):
        for metric in cols:
            w = q[metric].unstack("model")
            u = dict(zip(keys,label if isinstance(label,tuple) else [label]))
            for name,v in [("slow_vs_short",w.short-w.slow),("feedback_vs_short",w.short-w.feedback),
                           ("feedback_given_slow",w.slow-w.both),("slow_given_feedback",w.feedback-w.both),
                           ("interaction",w.slow-w.both-w.short+w.feedback)]:
                out.append(dict(u,metric=metric,contrast=name,gain=v.mean(),wins=sum(v>1e-12),
                                ties=sum(abs(v)<=1e-12),p=flips(v),omit_min=(v.sum()-v.max())/6,
                                omit_max=(v.sum()-v.min())/6))
    return pd.DataFrame(out)


def evaluate():
    lags = ["first_mse","late_mse","high_mse","excess_mse"]
    errors = animals(read("held_lags"),["area","model"],lags)
    errors.groupby(level=[0,1]).mean().to_csv("lag_errors.csv")
    factorial(errors,["area"],lags).to_csv("lag_contrasts.csv",index=False)

    plan = read("design")
    fits = read("memory_fits")
    assert fits.valid.all()
    q = plan.merge(fits[["id","order","d2"]].rename(columns={"order":"p"}),on="id")
    assert len(q)==1600 and ((q.p==q.order)|(q.p==q.alternate)).all()
    ix = ["area","p","model"]+KEY
    d = q.groupby(ix+["seconds"]).d2.mean().unstack()
    d["W"] = d[2]-d[5]
    d.to_csv("per_date.csv")
    means = d.groupby(level=ix[:4]).mean().groupby(level=ix[:3]).mean()
    means.to_csv("averages.csv")
    # Inter-order changes are scored without refitting a parameter to either order.
    wide = d["W"].unstack("p")
    inc = []
    for area,z in wide.groupby(level="area"):
        q = z.droplevel("area")
        observed = q.loc["test"]
        b = observed.groupby("animal").mean()
        mean = ((b.sum()-b)/6).reindex(observed.index,level="animal")
        for name in MODELS+["mean"]:
            v = mean if name=="mean" else q.loc[name]
            for low,high in ((5,10),(10,12),(10,15),(5,15)):
                target = observed[high]-observed[low]
                pred = v[high]-v[low]
                cell = pd.DataFrame(dict(actual=target,prediction=pred,error=abs(pred-target)))
                u = cell.groupby("animal").mean()
                inc.append(dict(area=area,model=name,low=low,high=high,
                                same_sign=int((u.actual*u.prediction>0).sum()),**u.mean().to_dict()))
    pd.DataFrame(inc).to_csv("increments.csv",index=False)
    rows = []
    for (area,p),z in d.groupby(level=["area","p"]):
        g = z.droplevel(["area","p"])
        obs = g.loc["test"]
        baseline = obs.groupby(level="animal").mean()
        baseline = (baseline.sum()-baseline)/6
        for name in MODELS+["mean"]:
            pred = g.loc[name] if name!="mean" else baseline.reindex(obs.index,level="animal")
            assert obs.index.equals(pred.index)
            diff = pred-obs
            rows.append(pd.DataFrame(dict(area=area,order=p,model=name,
                           distance=abs(diff[[2,5]]).mean(1),window=abs(diff.W),
                           bias=diff.W,distance_bias=diff[[2,5]].mean(1))).reset_index())
    dates = pd.concat(rows,ignore_index=True)
    dates.to_csv("date_errors.csv",index=False)
    t = animals(dates,["area","order","model"],["distance","window","bias","distance_bias"])
    t.to_csv("animal_errors.csv")
    t.groupby(level=[0,1,2]).mean().to_csv("errors_multi.csv")
    factorial(t,["area","order"],["distance","window"]).to_csv("model_contrasts.csv",index=False)
    for k in ("distance","window"):
        m = t[k].groupby(level=[0,1,2]).mean().unstack()
        print(k,"both better than short and mean:",int(((m.both<m.short)&(m.both<m["mean"])).sum()),"/8")
    print("pooled prediction controls:")
    print(read("pool_summary")[["area","metric","mean","positive"]])


if __name__=="__main__":
    evidence()
    evaluate()
