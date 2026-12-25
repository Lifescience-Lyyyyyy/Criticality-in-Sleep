"""Reference availability, incremental prediction and held-out population covariance."""
import numpy as np,pandas as pd,json
from hashlib import sha256
from scipy.signal import periodogram
from response import center,windows,weights,gain,matched
from aligned import cross

def keep(n,bad):
    return ~np.isin(np.arange(n),bad)

def field(key,ch,mask):
    with np.load(f"{key}_{ch}.npz") as z:
        return [center(z[v][mask]) for v in ("full","early","late")]

def cortical(x):
    y=x.reshape(len(x),4,125,-1).mean(3)*25
    out=[]
    for t in [y,y[:,:,:50],y[:,:,75:]]:
        f,p=periodogram(t,fs=25,window="hann",scaling="spectrum")
        band=p[:,:,(f>=.5)&(f<=4)].sum(2)
        out.append(center(np.stack([t.mean(2),np.log1p(band)],axis=-1)))
    return out

def combine(*seqs):
    return [np.concatenate(items,axis=2) for items in zip(*seqs)]

def shifted(z):
    return [np.roll(x,len(x)//2,axis=0) for x in z]

def score(row):
    uid=row["asset"]
    g=row["group"]
    rng=np.random.default_rng(int(uid[:8],16)+46)
    with np.load(uid+".npz") as f:
        data={}
        for a,h in row["hashes"].items():
            x=f[a]
            assert sha256(x.tobytes()).hexdigest()==h
            data[a]=x.reshape(len(x),500,-1,x.shape[-1]).sum(2)
    area={"staged_field":"hpc","staged_CA3":"CA3","unstaged_DG":"DG"}[g]
    y=data[area]
    if g=="staged_field":
        sites={r["channel"]:r for r in json.load(open("contacts.json")) if r["asset"]==uid}
        masks={k:keep(len(y),r["bad_n"]) for k,r in sites.items()}
        good=masks[118]&masks[102]
        assert good.sum()>=30
        a,b=[field(uid,c,good[masks[c]]) for c in (118,102)]
        y=y[good]
    full,left,right=windows(y)
    w=weights(y.shape[2],y.shape[2]//2,rng)
    if g=="staged_field":
        base=[np.empty((len(y),4,0)) for _ in range(3)]
        first,both=a,combine(a,b)
    else:
        ctx=data["RSC" if g=="staged_CA3" else "cortex"]
        ids=np.array_split(rng.permutation(ctx.shape[2]),2)
        a,b=[cortical(ctx[:,:,i]) for i in ids]
        first,both=a,cortical(ctx)
        pre=["CA1"] if area=="CA3" else ["CA1","CA3"]
        base=combine(*[[v.mean(2,keepdims=True) for v in windows(data[k])] for k in pre])
    reliability=[matched(a[0][:,:,j:j+1],b[0][:,:,j:j+1]) for j in (0,1)]
    rel={f"ref{j+1}":v[0] for j,v in enumerate(reliability)}
    rel.update({f"ref{j+1}_null":v[1] for j,v in enumerate(reliability)})
    for name,z in (("base",base),("one",combine(base,first)),("both",combine(base,both)),
                   ("wrong",combine(base,shifted(both)))):
        if not z[0].shape[2]:
            z=[None]*3
            r2=0.
        else:
            r2=gain(full,z[0],np.ones(len(y)))["r2"]
        same=cross(full,full,z[0],z[0],w)
        gap=cross(left,right,z[1],z[2],w)
        yield dict(asset=uid,animal=row["animal"],group=g,target=area,blocks=len(y),condition=name,
                   r2=r2,same=same,gap=gap,**rel)


if __name__=="__main__":
    rows=[r for r in json.load(open("counts.json")) if r["ds"]!="000003"]
    assert len(rows)==22
    df=pd.DataFrame([z for r in rows for z in score(r)])
    assert np.isfinite(df.select_dtypes("number")).all().all()
    df.to_csv("control_sessions.csv",index=False)
    animals=df.groupby(["group","target","animal","condition"]).mean(numeric_only=True).reset_index()
    animals.to_csv("control_animals.csv",index=False)
    table=animals.groupby(["group","condition"]).mean(numeric_only=True)
    table.to_csv("control.csv")
    print(table.round(5).to_string())
