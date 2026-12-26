"""Post hoc same-date matching and dependence on allocation of interactions."""
from itertools import permutations
import numpy as np
import pandas as pd
from repeatability import PERM,DAYS,bands
from scorelag import flips


def timing(a,b):
    rows=[]
    def compare(x,y,metric,term):
        x=x.set_index(DAYS)[term].sort_index()
        y=y.set_index(DAYS)[term].sort_index()
        assert x.index.equals(y.index)
        for mouse,u in x.groupby(level="animal"):
            v=y.loc[u.index]
            cost=abs(u.values[:,None]-v.values)
            n=len(u)
            rows.append(dict(metric=metric,term=term,animal=mouse,dates=n,
                aligned=np.trace(cost)/n,other=cost[~np.eye(n,dtype=bool)].mean()))
    x,y=bands("diagnostics.csv"),bands("markers.csv")
    for k in ("residual_tilt","both","slow","fast"):
        compare(x[x.seconds==5],y[y.seconds==5],"bands",k)
    for m in ("distance","W"):
        for k in ("observed","residual","shared"):
            compare(a[a.metric==m],b[b.metric==m],m,k)
    z=pd.DataFrame(rows)
    z.to_csv("date_losses.csv",index=False)
    out=[]
    for (m,k),v in z.groupby(["metric","term"]):
        d=v.other-v.aligned
        out.append(dict(metric=m,term=k,aligned=v.aligned.mean(),other=v.other.mean(),
                        improved=sum(d>0),p=flips(d)))
    t=pd.DataFrame(out)
    t.to_csv("date_control.csv",index=False)
    print(t.round(5).to_string(index=False))


def dependence(a,b):
    # Attribution tables retain only observed endpoints. Recover the six intermediates.
    def complete(frame,design,fits):
        f=pd.read_csv(fits).query("order>=10")
        z=pd.read_csv(design).merge(f,on="id")
        q=z.groupby(["animal","date","mix","seconds"]).d2.mean().unstack()
        q["distance"],q["W"]=q[5],q[2]-q[5]
        w=q[["distance","W"]].stack().unstack("mix").reset_index()
        w.columns=["animal","date","metric"]+list(w.columns[3:])
        t=frame.merge(w,on=DAYS+["metric"],validate="one_to_one",suffixes=("","_fit"))
        assert len(t)==len(frame) and np.allclose(t.WWW,t.WWW_fit) and np.allclose(t.NNN,t.NNN_fit)
        return t
    a=complete(a,"design.csv","spectra_fits.csv")
    b=complete(b,"layout.csv","retest_fits.csv")
    def terms(t,path):
        if path=="mean":return t.residual.values,t.shared.values
        state=list("WWW")
        v={}
        for key in path:
            start="".join(state)
            state["RDH".index(key)]="N"
            v[key]=(t["".join(state)]-t[start]).values
        assert np.allclose(v["R"]+v["D"]+v["H"],t.observed)
        return v["D"],v["H"]
    def center(t):
        return t-t.mean()
    rows=[]
    for m in ("distance","W"):
        def later(v):
            t=v[v.metric==m].sort_values(DAYS)
            return t[t.duplicated("animal")].groupby("animal").mean(numeric_only=True)
        x,y=later(a),later(b)
        assert x.index.equals(y.index)
        for path in ["mean"]+["".join(p) for p in permutations("RDH")]:
            da,ha=map(center,terms(x,path))
            db,hb=map(center,terms(y,path))
            cross=da@hb/7+ha@db/7
            null=(hb[PERM]@da+ha[PERM]@db)/7
            omit=[]
            for j in range(7):
                r,s,t,u=[center(np.delete(q,j)) for q in (da,ha,db,hb)]
                omit.append((r@u+s@t)/6)
            rows.append(dict(metric=m,path=path,A=2*da@ha/7,B=2*db@hb/7,cross=cross,
                low=min(omit),high=max(omit),p=np.mean(null<=cross+1e-14)))
    tab=pd.DataFrame(rows)
    tab.to_csv("paths.csv",index=False)
    print(tab.round(6).to_string(index=False))


if __name__=="__main__":
    x=pd.read_csv("attribution.csv").query("group=='test' and order=='high'")
    y=pd.read_csv("components.csv").query("order=='high'")
    timing(x,y)
    dependence(x,y)
