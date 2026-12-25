"""Reconstruct signed region differences and average 24 orders of restoring moment components."""
import hashlib,json
from itertools import product,permutations
from pathlib import Path
import numpy as np
import pandas as pd

PARTS=["shared","unit","local","time"]
KEYS=["day","animal","state","order"]


def read():
    meta=json.load(open("components.json"))
    receipt=json.load(open("components_receipt.json"))
    assert receipt["input_sha256"]==hashlib.sha256(Path("components.json").read_bytes()).hexdigest()
    f=pd.read_csv("components_fits.csv")
    assert receipt["valid"]==receipt["fits"]==len(f)==2*len(meta)
    assert f.valid.all() and f.d2.notna().all() and not f.duplicated(["id","order"]).any()
    df=f.merge(pd.DataFrame(meta)[KEYS[:3]+["id","area","mode"]],on="id",validate="m:1")
    errors=[]
    for mode,archive,suffix in [("m15","dc","111"),("two","drift","2")]:
        ref=pd.read_csv(archive+"_fits.csv").set_index(["id","order"])
        for r in df[df["mode"]==mode].itertuples():
            name=r.id.rsplit("_",1)[0]+"_"+suffix
            errors.append(abs(ref.loc[(name,r.order),"d2"]-r.d2))
    assert len(errors)==224 and max(errors)<1e-5
    print("Endpoint replay",len(errors),max(errors))
    return df


def allocation(curves):
    # Also record the response when removing just one component from the complete curve.
    a=np.array([curves[f"m{i:02d}"] for i in range(16)])
    b=np.array([curves["two"] if i&8 else curves["shuffle2"] for i in range(16)])
    def shapley(x):
        steps=[]
        for seq in permutations(range(4)):
            z=np.zeros(4)
            mask=0
            for i in seq:
                z[i]=x[mask|1<<i]-x[mask]
                mask|=1<<i
            steps.append(z)
        return np.mean(steps,axis=0)
    out=dict(d20=a[-1],d2=b[-1],observed=b[-1]-a[-1],null=b[0]-a[0],
             no_shared=b[-1]-a[14],wrong=b[-1]-curves["wrong"],
             shuffled=b[0]-curves["intact_shuffle"],shuffled_resid=b[0]-curves["shuffle20"],
             short_shuffled=b[0]-curves["short_only"],ordered_only=b[-1]-curves["order_only"],
             no_slow=b[8]-a[8],no_extra=b[9]-a[9])
    for name,x in [("",b-a),("twenty_",a),("two_",b)]:
        for j,value in enumerate(shapley(x)):
            out[name+PARTS[j]]=value
    for j,name in enumerate(PARTS):
        i=15-(1<<j)
        out["without_"+name]=b[i]-a[i]
        out["drop_"+name]=out["observed"]-out["without_"+name]
    assert np.isclose(sum(out[k] for k in PARTS)+out["null"],out["observed"])
    return out


def exact(v):
    signs=np.array(list(product([-1,1],repeat=len(v))))
    return np.mean(abs(signs@v)>=abs(v.sum())-1e-10)


def analyze(data):
    a=data.pivot(index=KEYS+["area"],columns="mode",values="d2")
    rows=[]
    for k,v in a.iterrows():
        row=dict(zip(KEYS+["area"],k))
        rows.append(dict(**row,**allocation(v)))
    f=pd.DataFrame(rows)
    g=f.set_index(KEYS+["area"])
    gap=(g.xs("DG",level="area")-g.xs("CA3",level="area")).reset_index()
    assert len(gap)==56 and np.max(np.abs(gap.null))<1e-8
    assert np.allclose(gap.observed,gap[PARTS].sum(axis=1))
    gap["direct_order"]=gap.observed-gap.shuffled
    gap["slow_all"]=gap.shared+gap.unit+gap.local
    gap["aligned_control"]=gap.wrong-gap.no_shared
    key=["day","state","order"]
    mean=gap.groupby(key).mean(numeric_only=True).reset_index()
    regions=f.groupby(key+["area"]).mean(numeric_only=True).reset_index()
    stats=[]
    for k,d in gap.groupby(key):
        for term in PARTS+["observed","no_shared","shuffled","drop_shared","direct_order","slow_all","aligned_control"]:
            x=d[term].to_numpy()
            assert len(x)==7
            loo=(x.sum()-x)/6
            r=dict(zip(key,k))
            r.update(term=term,mean=x.mean(),positive=int((x>0).sum()),median=np.median(x),
                     min_loo=min(loo),max_loo=max(loo))
            if k==("first","NREM",5) and term in PARTS:
                r["p"]=exact(x)
            stats.append(r)
    tests=pd.DataFrame(stats)
    j=tests.p.dropna().sort_values().index
    assert len(j)==4
    tests.loc[j,"holm"]=np.maximum.accumulate(tests.loc[j,"p"].values*[4,3,2,1]).clip(max=1)
    return f,gap,mean,regions,tests

if __name__=="__main__":
    f,gap,mean,regions,tests=analyze(read())
    for k,d in [("endpoints",f),("animals",gap),("summary",mean),("regions",regions),("stats",tests)]:
        d.to_csv(k+".csv",index=False,float_format="%.12g")
    print(mean[["day","state","order","d20","d2","observed",*PARTS,"no_shared","wrong","shuffled","short_shuffled","no_slow"]].round(5).to_string(index=False))
    print(tests[tests.p.notna()].round(5).to_string(index=False))
    print(gap.query("state=='NREM' and order==5")[["day","animal","observed",*PARTS,"drop_shared","no_slow"]].round(4).to_string(index=False))
