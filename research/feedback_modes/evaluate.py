"""Animal-level scores and four-factor decomposition. No parameter fitting here."""
import json
from pathlib import Path
from hashlib import sha256
from itertools import permutations
import numpy as np
import pandas as pd

MODELS=["obs","new","old","mean"]
DATES=["first","repeat","extra"]
CA=["001695","001880"]


def load():
    d=pd.read_csv("index.csv",dtype={"day":str,"state":str})
    parts=[]
    for name in ("triad","modes"):
        rc=json.load(open(name+"_receipt.json"))
        f=pd.read_csv(name+"_fits.csv")
        assert rc["input_sha256"]==sha256(Path(name+".json").read_bytes()).hexdigest()
        assert len(f)==rc["fits"]==rc["valid"] and f.valid.all()
        parts.append(f.assign(source=name))
    f=pd.concat(parts).pivot(index=["source","id"],columns="order",values="d2")
    x=d.join(f,on=["source","id"],validate="many_to_one")
    assert not x.isna().any().any()
    return x.melt(id_vars=list(d),value_vars=[5,10],var_name="order",value_name="distance")


def factors(data):
    y=data.pivot(index=["order","area","kind","state"],columns="seconds",values="distance")
    y["shift"]=y[2]-y[20]
    y["early"]=y[5]-y[20]
    y["late"]=y[2]-y[5]
    y.to_csv("masks.csv")
    out=[]
    for (p,a),g in y.groupby(level=["order","area"]):
        x=g.droplevel(["order","area"])
        for w in ("shift","early","late"):
            t=x.loc["mix",w]
            gain=np.zeros(4)
            for order in permutations(range(4)):
                mask=0
                for j in order:
                    z=mask|(1<<j)
                    gain[j]+=(t[str(z)]-t[str(mask)])/24
                    mask=z
            inter=t["15"]-t["0"]
            assert abs(gain.sum()-inter)<1e-10
            row=dict(order=p,area=a,window=w,NREM=t["0"],REM=t["15"],I=inter,
                     strength=gain[0],duration=gain[1],rhythm=gain[2],background=gain[3])
            for k in ("aperiodic","private_flat","local_flat"):
                row[k]=x.loc[(k,"15"),w]-x.loc[(k,"0"),w]
            out.append(row)
    frame=pd.DataFrame(out)
    print(frame.query("window=='shift'").round(4).to_string(index=False))
    frame.to_csv("mechanism.csv",index=False)


def endpoints(data):
    keys=["day","animal","order","area","state","seconds"]
    q=data.groupby(keys+["kind"]).distance.mean().unstack()
    ref=q.xs("first").obs
    def baseline(k):
        _,m,p,a,s,w=k
        v=ref.xs((p,a,s,w),level=["order","area","state","seconds"])
        return v[v.index!=m].mean()
    q["mean"]=[baseline(k) for k in q.index]
    assert not q.isna().any().any()
    wide=q.unstack("seconds")
    g={str(i):wide.xs(i,axis=1,level="seconds") for i in [20,5,2]}
    g.update(shift=g["2"]-g["20"],early=g["5"]-g["20"],late=g["2"]-g["5"])
    z=pd.concat(g,names=["window"]).dropna(how="all")
    def diff(z,key,a,b,k):
        v=z.xs(a,level=key)-z.xs(b,level=key)
        return pd.concat([z.reset_index(),v.reset_index().assign(**{key:k})],ignore_index=True)
    y=diff(z,"state","REM","NREM","interaction")
    u=diff(y.set_index(["day","animal","order","area","state","window"]),"area","DG","CA3","gap")
    u=u.dropna(subset=MODELS,how="all")
    assert not u.isna().any().any()
    u.to_csv("forecast.csv",index=False)
    return u

def scores(q):
    keys=["day","order","area","state","window"]
    s=q.groupby(keys)[MODELS].mean()
    s["n"]=q.groupby(keys).size()
    s["positive"]=q.assign(pos=q.obs>0).groupby(keys).pos.sum()
    for k in MODELS[1:]:
        z=q.assign(err=abs(q[k]-q.obs),sign=q[k]*q.obs>0)
        s[k+"_mae"]=z.groupby(keys).err.mean()
        s[k+"_sign"]=z.groupby(keys).sign.sum()
    s.to_csv("effects.csv")
    stats=[]
    paired=q.area!="gap"
    state=q.state!="interaction"
    for name,mask in {"distance":paired&state&q.window.isin(["2","20"]),
                      "window":paired&state&(q.window=="shift"),
                      "state":paired&~state&q.window.isin(["2","20"]),
                      "five":paired&state&(q.window=="5")}.items():
        x=q[mask].set_index(["day","order","animal"])
        e=x[MODELS[1:]].sub(x.obs,axis=0).abs().groupby(level=[0,1,2]).mean()
        e["beats_old"]=e.new<e.old
        e["beats_mean"]=e.new<e["mean"]
        stats.append(e.reset_index().assign(task=name))
    err=pd.concat(stats)
    err.to_csv("errors.csv",index=False)
    av=err.groupby(["day","order","task"])[MODELS[1:]].mean()
    av.to_csv("mae.csv")
    for p in (5,10):
        ca=s.loc[[(day,p,"CA3","interaction","shift") for day in CA]]
        g=s.loc[[(day,p,"gap","NREM","shift") for day in DATES]]
        rem=s.loc[[(day,p,"gap","REM","shift") for day in DATES]]
        d=av.loc[[(day,p,"distance") for day in DATES]]
        main=(ca.new>0).all() and (ca.new_mae<ca.old_mae).all()
        all_tests=(main and (g.new.values>abs(rem.new.values)).all() and (g.new_mae<=g.mean_mae).all()
                   and (ca.new_mae<=ca.mean_mae).all() and (d.new<=d["mean"]).all())
        print("order",p,"CA3",bool(main),"joint",bool(all_tests))
        print(pd.concat([ca,g,rem])[["obs","new","old","new_mae","old_mae","mean_mae"]].round(4).to_string())


if __name__=="__main__":
    data=load()
    factors(data[data.day=="factor"])
    scores(endpoints(data[data.day!="factor"]))
