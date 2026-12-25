"""Check covariance bias from conditioning early and late intervals on a common total."""
import json
import numpy as np
import pandas as pd
from score import AREAS, KEYS
from response import projection, matched, center, banks, weights, windows


def cross(y0,y1,x0,x1,w):
    u,v = projection(y0,x0),projection(y1,x1)
    both = [matched(left[j]@w[0],right[1-j]@w[1])
            for left,right in ((u,v),(v,u)) for j in (0,1)]
    r,null = np.mean(both,axis=0)
    return r-null


def verify():
    rng = np.random.default_rng(1106)
    w = weights(10,5,rng)
    a,b = [center(rng.normal(size=(600,4,1))) for _ in range(2)]
    u,v = [z+center(rng.normal(size=(600,4,10))) for z in (a,b)]
    naive = cross(u,v,a+b,a+b,w)
    aligned = cross(u,v,a,b,w)
    assert naive<-.5 and abs(aligned)<.08
    print("Independent early and late signals, sum control / separate controls",naive,aligned)


def score(row):
    key = row["asset"]
    ext = row["day"]=="unstaged"
    with np.load(key+".npz") as z:
        raw = {a:z[a] for a in AREAS}
        if ext:
            extra = [windows(z[k]) for k in ("cortex","CA1")]
        else:
            fields = [-center(z["relative"]),center(z["absolute"])]
    rng = np.random.default_rng(int(key[:8],16))
    for subset in (["all"] if ext else ["all","off_shank","separate"]):
        x = raw.copy()
        pools = {}
        if subset=="off_shank":
            x = {a:x[a][:,:,np.array(row[a])!=row["shank"]] for a in AREAS}
        if subset=="separate":
            pools = {a:banks(np.array(row[a])) for a in AREAS}
            k = min(len(g) for pair in pools.values() for g in pair)
        else:
            k = min(x[a].shape[2]//2 for a in AREAS)
        if k<2:
            continue
        series = {a:windows(x[a]) for a in AREAS}
        for a,b in (AREAS,AREAS[::-1]):
            w = weights(x[a].shape[2],k,rng,pools.get(a))
            base = dict(day=row["day"],animal=row["animal"],asset=key,subset=subset,area=a)
            full,y0,y1 = series[a]
            p = [q.mean(2,keepdims=True) for q in series[b]]
            def ref(i,n):
                refs = [q[i].mean(2) for q in extra] if ext else fields[:n]
                return np.dstack(refs+[p[i]])
            def result(name,val):
                return dict(base,model=name,net=val)
            yield result("original",cross(y0,y1,ref(0,1),ref(0,1),w))
            yield result("segmented",cross(y0,y1,p[1],p[2],w))
            yield result("joint",cross(y0,y1,ref(1,1),ref(2,1),w))
            if not ext:
                yield result("both",cross(y0,y1,ref(1,2),ref(2,2),w))
                yield result("both_full",cross(full,full,ref(0,2),ref(0,2),w))
            if subset=="all":
                def one(name):
                    q = x[name].reshape(len(x[name]),4,5,25,-1)
                    return center(q.sum(3).astype(float))
                y,h = one(a),one(b).mean(3,keepdims=True)
                for d in range(1,5):
                    yield result("gap"+str(d-1),cross(y[:,:,0],y[:,:,d],h[:,:,0],h[:,:,d],w))


def gains():
    data = pd.read_csv("animals.csv")
    result = []
    for keys,m in data[data.reference.isin(["relative","absolute","cortex","joint"])].groupby(KEYS[:-1]):
        v = m.pivot(index="animal",columns="area",values="scaled")
        d = v.DG-v.CA3
        x = (v.sum()-v)/(len(v)-1)
        stats = dict(n=len(v),positive=int((d>0).sum()),difference=d.mean())
        if keys[2]!="joint" and (m.groupby("area").r2.mean()>0).all() and (v.gt(0).mean()>.5).all():
            ratio = x.DG/x.CA3
            stats.update(ratio=v.DG.mean()/v.CA3.mean(),lo=ratio.min(),hi=ratio.max())
        result.append(dict(zip(KEYS[:-1],keys),**stats))
    pd.DataFrame(result).to_csv("gains.csv",index=False)


if __name__=="__main__":
    verify()
    known = pd.read_csv("sessions.csv")
    rows = json.load(open("reference.json"))
    df = pd.DataFrame([s for r in rows if r["status"]=="ok" for s in score(r)])
    match = ["asset","area","subset"]
    anchor = df[df.model=="original"].merge(known[known.reference=="joint"],on=match,validate="1:1")
    assert len(anchor)==len(known[known.reference=="joint"])
    assert np.allclose(anchor.net_x,anchor.gap_net,atol=1e-10)
    print("Reproduced",len(anchor),"anchors")
    df.to_csv("aligned_sessions.csv",index=False)
    group = pd.concat([df,df[df.day!="unstaged"].assign(day="combined")])
    mice = group.groupby(["subset","day","area","model","animal"]).net.mean().reset_index()
    mice.to_csv("aligned_animals.csv",index=False)
    a = mice[mice.subset=="all"]
    print(a.pivot_table(index=["day","area"],columns="model",values="net").round(4).to_string())
    gains()
