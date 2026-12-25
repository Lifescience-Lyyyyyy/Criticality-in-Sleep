"""Only after receipt verification. Equal animal weights within cohort."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd


def save(d,name):
    d.to_csv(name+".csv",index=False,float_format="%.12g")


def contrasts(d):
    out={}
    for area in sorted(set(d.columns.get_level_values(0))):
        for s in ("NREM","REM"):
            for w in (20,2):
                out[area,s,str(w)]=d[area,s,w]
            out[area,s,"shift"]=d[area,s,2]-d[area,s,20]
        for w in ("20","2","shift"):
            out[area,"state",w]=out[area,"REM",w]-out[area,"NREM",w]
    if ("DG","NREM","20") in out and ("CA3","NREM","20") in out:
        for s in ("NREM","REM","state"):
            for w in ("20","2","shift"):
                out["gap",s,w]=out["DG",s,w]-out["CA3",s,w]
    return pd.DataFrame(out).rename_axis(columns=["area","state","window"])


def main():
    rc=json.load(open("triad_receipt.json"))
    d=pd.read_csv("design.csv",dtype={"day":str})
    f=pd.read_csv("triad_fits.csv")
    assert rc["input_sha256"]==hashlib.sha256(Path("triad.json").read_bytes()).hexdigest()
    assert rc["valid"]==rc["fits"]==len(f) and f.valid.all()
    keys=["day","animal","area","state","seconds","order"]
    assert set(d.id)==set(f.id) and set(f.order)=={5,10}
    # Descriptive shape check. No use of these residuals to refit parameters.
    curves={r["id"]:r["gamma"] for r in json.load(open("triad.json"))}
    use=d[d.model.isin(["obs","full","kernel"])]
    lags=["lag"+str(i) for i in range(1,11)]
    q=pd.DataFrame([curves[k] for k in use.id],columns=lags,index=use.index)
    strata=["day","area","state","seconds","model"]
    avg=use.join(q).groupby(strata+["animal"])[lags].mean().groupby(strata).mean()
    avg["rebound"]=avg[["lag3","lag4"]].mean(axis=1)-avg["lag2"]
    save(avg.reset_index(),"lags")
    x=d.merge(f[["id","order","d2"]],on="id")
    y=x.groupby(keys+["model"]).d2.mean().unstack()
    assert not y.isna().any().any()
    tr=y.xs("first").obs
    def average(k):
        day,mouse,a,s,w,p=k
        q=tr.xs((a,s,w,p),level=["area","state","seconds","order"])
        return q[q.index!=mouse].mean()
    y["mean"]=[average(k) for k in y.index]
    wide=y.stack().unstack(["area","state","seconds"])
    z=contrasts(wide).stack(["area","state","window"],future_stack=True).unstack("model").dropna(how="all")
    assert not z.isna().any().any()
    z=z.reset_index()
    save(z,"animals")
    models=[k for k in y.columns if k!="obs"]
    long=z.melt(id_vars=["day","animal","order","area","state","window","obs"],value_vars=models,
                var_name="model",value_name="prediction")
    long["error"]=(long.prediction-long.obs).abs()
    long["sign"]=(np.sign(long.obs)==np.sign(long.prediction)).astype(int)
    by=["day","order","area","state","window","model"]
    sums=long.groupby(by).agg(n=("animal","size"),obs=("obs","mean"),pred=("prediction","mean"),
                              mae=("error","mean"),same_sign=("sign","sum")).reset_index()
    save(sums,"effects")
    a=long.area!="gap"
    b=long.state!="state"
    w=long.window!="shift"
    tasks={"distance":a&b&w,"window":a&b&~w,"state":a&~b&w,"regional":~a&b&w,
           "G_NREM":~a&(long.state=="NREM")&~w,"G_REM":~a&(long.state=="REM")&~w,
           "G_state":~a&~b&~w}
    base=["day","order","model"]
    pieces=[]
    for name,mask in tasks.items():
        q=long.loc[mask].groupby(base+["animal"]).error.mean().unstack("model")
        val=q.stack().rename("mae").reset_index()
        val["task"]=name
        val["gain"]=(q.sub(q["mean"],axis=0)*-1).stack().values
        val["win"]=(val.gain>1e-10).astype(int)
        pieces.append(val)
    err=pd.concat(pieces,ignore_index=True)
    summary=err.groupby(base+["task"]).agg(mae=("mae","mean"),gain=("gain","mean"),
                                            wins=("win","sum"),n=("animal","size")).reset_index()
    save(summary,"errors")
    g=sums.query("model=='full' and area=='gap' and window=='shift' and state!='state'")
    print(g.round(4).to_string(index=False))
    for p in (5,10):
        q=summary.query("model=='full' and order==@p")
        e=g.query("order==@p").pivot(index="day",columns="state",values="pred")
        direction=((e.NREM>0)&(e.NREM>e.REM.abs())).all()
        gates=q[((q.day!="repeat")&q.task.isin(["distance","window","state"]))|
                ((q.day=="first")&(q.task=="G_NREM"))]
        assert len(gates)==13
        print(p,"direction",bool(direction),"MAE gates",sum(gates.gain>=0),"/",len(gates))
        print(q.pivot(index="day",columns="task",values="gain").round(4).to_string())


if __name__=="__main__":
    main()
