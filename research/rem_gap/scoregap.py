"""Score audited REM gap models on late blocks and across dates."""
import numpy as np
import pandas as pd
from dates import stability, windows, KEY
from scorelag import read, flips

MODELS = ["equal","gain","residual","joint","slow"]
INDEX = ["model","area","p"]+KEY
METRICS = ["distance","gap","CA3_d","DG_d","CA3_W","DG_W","bias","observed","predicted"]


def results():
    q = read("mapping")
    v = read("gap_fits")
    assert v.valid.all() and len(v)==1872
    t = q.merge(v[["id","order","d2"]].rename(columns={"order":"p"}),on="id")
    assert len(t)==1920 and ((t.p==t.order)|(t.p==t.alternate)).all()
    d = t.groupby(INDEX+["seconds"]).d2.mean().unstack()
    d["W"] = d[2]-d[5]
    d = d.reset_index().rename(columns={2:"2",5:"5"})
    old = read("per_date").query("model in ('test','slow')")
    g = pd.concat([d,old],ignore_index=True)
    assert not g.duplicated(INDEX).any() and len(g)==1216
    g.to_csv("predictions.csv",index=False)
    return g


def reliability(g):
    estimates,detail,shapes = [],[],{}
    for name in ["test","early","pooled"]:
        t = g[g.model==name]
        q,r = stability(t,"late" if name=="test" else name)
        estimates.append(q)
        detail.append(r)
        shapes[name] = windows(t)
    pd.concat(estimates).to_csv("stability.csv",index=False)
    pd.concat(detail).to_csv("carried.csv",index=False)
    rows = []
    for k,w in shapes["early"].items():
        for y in w:
            a,b = w[y],shapes["test"][k][y]
            by = lambda s:s.groupby("animal")
            da,db = [s-by(s).transform("mean") for s in (a,b)]
            cov = by(da*db).sum()/(by(a).size()-1)
            single = (by(a).var()+by(b).var())/2
            noise = by((a-b)**2).mean()/2
            rows.append(dict(p=k,target=y,covariance=cov.mean(),positive=sum(cov>0),
                             single=single.mean(),disagreement=noise.mean(),
                             within_product=by(a*b).mean().mean(),p_flip=flips(cov)))
    pd.DataFrame(rows).to_csv("halves.csv",index=False)


def score(t,pred,meta):
    ca,dg = [t.W[a] for a in ("CA3","DG")]
    goal = ca-dg
    result = pred.W.CA3-pred.W.DG
    d = abs(t-pred)
    a,b = [(d["2"][k]+d["5"][k])/2 for k in ("CA3","DG")]
    return pd.DataFrame(dict(meta,distance=(a+b)/2,gap=abs(result-goal),CA3_d=a,DG_d=b,
                        CA3_W=d.W.CA3,DG_W=d.W.DG,bias=result-goal,
                        observed=goal,predicted=result)).reset_index()


def errors(d):
    chunks = []
    for p in (5,10,12,15):
        z = d[d.p==p].set_index(["model"]+KEY+["area"])[["2","5","W"]].unstack("area").sort_index()
        obs = z.loc["test"]
        later = obs[obs.groupby("animal").cumcount()>0]
        for mode,t in [("same",obs),("future",later)]:
            assert len(t)==(19 if mode=="same" else 12)
            means = t.groupby("animal").mean()
            for name in MODELS+["mean","early"]:
                if name=="mean":
                    v = ((means.sum()-means)/6).reindex(t.index,level="animal")
                elif mode=="same":
                    v = z.loc[name]
                else:
                    v = z.loc[name].groupby("animal").first().reindex(t.index,level="animal")
                assert v.index.equals(t.index) and v.notna().all().all()
                chunks.append(score(t,v,dict(mode=mode,p=p,model=name)))
    a = pd.concat(chunks,ignore_index=True)
    a.to_csv("date_errors.csv",index=False)
    ix = ["mode","model","p","animal"]
    m = a.groupby(ix)[METRICS].mean().reset_index()
    h = m[m.p>=10].groupby(["mode","model","animal"])[METRICS].mean().reset_index()
    h["p"] = "high"
    c = pd.concat([m,h],ignore_index=True)
    c["sign"] = (c.predicted*c.observed>0).astype(int)
    c.to_csv("mouse.csv",index=False)
    avg = c.groupby(ix[:-1]).mean(numeric_only=True)
    avg.to_csv("errors.csv")
    print(avg.xs("high",level="p")[["distance","gap","observed","predicted"]].round(5))
    return h

def compare(h):
    rows = []
    for mode,b in h.groupby("mode"):
        for metric in METRICS[:6]:
            t = b.pivot(index="animal",columns="model",values=metric)
            pairs = [(model,ref) for model in MODELS[:4] for ref in ("slow","mean")]
            pairs += [("gain","equal"),("residual","equal"),("joint","gain"),("joint","residual")]
            for model,ref in pairs:
                v = t[ref]-t[model]
                omit = (v.sum()-v)/6
                rows.append(dict(mode=mode,metric=metric,model=model,ref=ref,gain=v.mean(),
                                 wins=sum(v>1e-10),drop_low=omit.min(),drop_high=omit.max(),p=flips(v)))
    pd.DataFrame(rows).to_csv("contrasts.csv",index=False)


def shared():
    t = read("weights").merge(read("synchrony"),on=["asset",*KEY],validate="many_to_one")
    q = t.groupby(["model",*KEY]).mean(numeric_only=True).groupby(["model","animal"]).mean()
    q.to_csv("components.csv")
    d = q.groupby("model").mean()
    d["wins"] = (q.cross_error<q.zero).groupby("model").sum()
    d["reduction"] = 1-d.cross_error/d.zero
    d.to_csv("cross.csv")
    print(d[["cross_error","zero","reduction","wins"]].round(6))
    u = t[t.model=="joint"]
    print("profile spans 1:",sum((u.profile_low<=1)&(u.profile_high>=1)),
          "full grid:",sum((u.profile_low==.5)&(u.profile_high==2)))


if __name__=="__main__":
    g = results()
    reliability(g)
    compare(errors(g))
    shared()
