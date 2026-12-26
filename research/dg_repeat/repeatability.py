"""Score temporal transfer and distinguish mean opposition from individual cancellation."""
from itertools import permutations
import numpy as np
import pandas as pd
from scorebands import attribution
from scorelag import flips

TERMS=["observed","rate","residual","shared"]
MODELS=["mean","direct","D","H","dual","half","full","signed"]
DAYS=["animal","date"]
ID=["order","metric","animal"]
PERM=np.array(list(permutations(range(7))))


def outcomes():
    fits=pd.read_csv("retest_fits.csv")
    assert fits.valid.all() and len(fits)==1616
    u=pd.read_csv("layout.csv").merge(fits[["id","order","d2"]],on="id",validate="one_to_many")
    assert len(u)==1600
    keys=["order",*DAYS,"mix"]
    t=u.groupby(keys+["seconds"]).d2.mean().unstack()
    t["distance"],t["W"]=t[5],t[2]-t[5]
    t=t[["distance","W"]].reset_index()
    high=t[t.order>=10].groupby(keys[1:])[["distance","W"]].mean().reset_index()
    high["order"]="high"
    v=pd.concat([t,high])
    v["order"]=v.order.astype(str)
    m=v.set_index(keys)
    b=pd.concat([attribution(m[k]).assign(metric=k) for k in ["distance","W"]])
    b.to_csv("components.csv",index=False)
    a=pd.read_csv("attribution.csv").query("group=='test'")
    return a,b


def bands(table):
    v=pd.read_csv(table)
    if "group" in v:v=v[v.group=="test"]
    for b in ("slow","fast"):
        v[b]=v[b+"_kept"]-v[b+"_null"]
    v["both"]=(v.slow+v.fast)/2
    q=v.groupby(["state","seconds",*DAYS])[["residual_tilt","slow","fast","both"]].mean()
    return (q.loc["NREM"]-q.loc["WAKE"]).reset_index()


def compare(x,y,kind,order):
    # Rows are recipients, columns are possible first-date identities.
    x,y=x.sort_index(),y.sort_index()
    assert x.index.equals(y.index) and x.index.is_unique
    first=x.groupby(level=0).first()
    later=~x.index.get_level_values(0).duplicated()
    a,b=x[~later],y[~later]
    z=b.groupby(level=0).mean()
    aligned=a.groupby(level=0).mean()
    assert len(z)==7 and len(a)==17
    rows,animals=[],[]
    for name in x.columns:
        f=first[name].to_numpy()
        cost=np.stack([np.mean(abs(t.values[:,None]-f),axis=0) for _,t in b[name].groupby(level=0)])
        observed=np.diag(cost)
        random=cost.mean(1)
        same=(a[name]-b[name]).abs().groupby(level=0).mean()
        null=cost[np.arange(7),PERM].mean(1)
        p=np.mean(null<=observed.mean()+1e-14)
        r=first[name].corr(z[name])
        passed=r>0 and observed.mean()<random.mean() and sum(observed<random)>=5 and p<=.05
        rows.append(dict(metric=kind,order=order,term=name,first=first[name].mean(),future=z[name].mean(),
                   r=r,same_r=aligned[name].corr(z[name]),same_mae=same.mean(),first_mae=observed.mean(),
                   random_mae=random.mean(),helped=sum(observed<random),p=p,passed=passed))
        for i,m in enumerate(z.index):
            animals.append(dict(metric=kind,order=order,term=name,animal=m,first=f[i],future=z.loc[m,name],
                          later_A=aligned.loc[m,name],same_mae=same.loc[m],first_mae=observed[i],random_mae=random[i]))
    return rows,animals


def repeat(a,b):
    pairs=[]
    for (order,m),u in a.groupby(["order","metric"]):
        v=b[(b.order==order)&(b.metric==m)]
        pairs.append(compare(u.set_index(DAYS)[TERMS],v.set_index(DAYS)[TERMS],m,order))
    older,newer=bands("diagnostics.csv"),bands("markers.csv")
    for sec in [5,2]:
        pairs.append(compare(older.set_index(["seconds",*DAYS]).loc[sec],
                             newer.set_index(["seconds",*DAYS]).loc[sec],"bands",str(sec)+"s"))
    for f,rows in zip(["repeatability","identity"],zip(*pairs)):
        pd.DataFrame([r for block in rows for r in block]).to_csv(f+".csv",index=False)


def test(a,b,frozen):
    records=[]
    for sample,v in (("A",a),("B",b)):
        u=v[ID+["date",*TERMS]].merge(frozen,on=ID,validate="many_to_one")
        z=u[u.date>u.initial_date].copy()
        assert len(z)==170
        z["sample"]=sample
        records.append(z)
    df=pd.concat(records)
    df.to_csv("predictions.csv",index=False)
    errors=df[MODELS].sub(df.observed,axis=0).abs()
    keys=["sample","order","metric","animal"]
    q=pd.concat([df[keys],errors],axis=1).groupby(keys).mean()
    q.to_csv("mouse_errors.csv")
    scores=[]
    for (sample,p,k),u in q.groupby(level=keys[:-1]):
        for model in MODELS:
            gain=u["mean"]-u[model]
            leave=(gain.sum()-gain)/6
            scores.append(dict(sample=sample,order=p,metric=k,model=model,mae=u[model].mean(),
                 gain=gain.mean(),better=sum(gain>0),low=leave.min(),high=leave.max(),p=flips(gain)))
    s=pd.DataFrame(scores)
    s.to_csv("scores.csv",index=False)
    print(s.query("order=='high' and sample=='B'").round(5).to_string(index=False))
    by_component(df)
    return df

def by_component(df):
    rows=[]
    for (sample,p,k),v in df.groupby(["sample","order","metric"]):
        for name,col in (("D","residual"),("H","shared")):
            base=(v["base_"+name]-v[col]).abs().groupby(v.animal).mean()
            for model in ("predicted","signed"):
                err=(v[model+"_"+name]-v[col]).abs().groupby(v.animal).mean()
                rows.append(dict(sample=sample,order=p,metric=k,term=name,model=model,base=base.mean(),
                    mae=err.mean(),gain=(base-err).mean(),better=sum(base>err+1e-12)))
    pd.DataFrame(rows).to_csv("individual_terms.csv",index=False)


def cancel(df):
    stats,animals=[],[]
    for (order,metric),v in df.groupby(["order","metric"]):
        for sample in ("A","B","forecast","signed"):
            u=v[v["sample"]==("A" if sample=="A" else "B")].set_index(DAYS).sort_index()
            p,q=("predicted_D","predicted_H") if sample=="forecast" else ("residual","shared")
            if sample=="signed":p,q="signed_D","signed_H"
            z=u[[p,q]].copy()
            z.columns=["D","H"]
            z["opposed"]=z.D*z.H<0
            z["gross"]=z.D.abs()+z.H.abs()
            z["cancelled"]=z.gross-(z.D+z.H).abs()
            mice=z.groupby(level=0).mean()
            animals.append(mice.assign(order=order,metric=metric,sample=sample).reset_index())
            d,h=mice.D.values,mice.H.values
            d,h=d-d.mean(),h-h.mean()
            var=np.mean((d+h)**2)
            null=np.mean((d+h[PERM])**2,axis=1)
            if sample=="A":da,ha=d,h
            if sample=="B":db,hb=d,h
            paired=cross=np.nan
            if sample=="B":
                paired=np.mean(da*db+ha*hb)
                cross=np.mean(da*hb+ha*db)
            stats.append(dict(order=order,metric=metric,sample=sample,
                opposed=mice.opposed.mean(),gross=mice.gross.mean(),cancelled=mice.cancelled.mean(),
                fraction=mice.cancelled.mean()/mice.gross.mean(),mean_D=mice.D.mean(),mean_H=mice.H.mean(),
                separate_variance=null.mean(),sum_variance=var,cross_term=2*np.mean(d*h),
                p=np.mean(null<=var+1e-14),across_same=paired,across_opposite=cross))
    pd.DataFrame(stats).to_csv("cancellation.csv",index=False)
    pd.concat(animals).to_csv("balance.csv",index=False)


if __name__=="__main__":
    a,b=outcomes()
    repeat(a,b)
    f=pd.read_csv("frozen.csv").merge(pd.read_csv("signed.csv"),on=ID+["initial_date"],validate="one_to_one")
    cancel(test(a,b,f))
