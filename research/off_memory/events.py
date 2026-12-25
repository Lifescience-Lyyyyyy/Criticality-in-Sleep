"""Independent detectors and held-out readouts in 60 s blocks, 40 ms per bin."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from verify import load_v1, records


def dump(path, rows):
    payload = (json.dumps(rows, allow_nan=False, separators=(",",":"))+"\n").encode()
    Path(path).write_bytes(payload)
    print(path,len(rows),sha256(payload).hexdigest(),flush=True)


def v1(row, states):
    session=row["session"]
    t,u,ids,iv=load_v1(row)
    starts={state:[int(i) for a,b in iv[state.upper()] for i in range(a,b-1200000+1,1200000)]
            for state in states}
    n=min(12,*(len(v) for v in starts.values()))
    for state in states:
        left=[starts[state][j] for j in np.rint(np.linspace(0,len(starts[state])-1,n)).astype(int)]
        blocks=[]
        for a in left:
            i,j=np.searchsorted(t,[a,a+1200000])
            flat=(t[i:j]-a)//800*len(ids)+u[i:j]
            blocks.append(np.bincount(flat,minlength=1500*len(ids)).reshape(1500,-1))
        meta=dict(source="V1",subject=session,session=session,region="V1",state=state,
                  blocks=n,units=len(ids),start_s=[i/20000 for i in left])
        yield meta,blocks


def detect(a,guard=0):
    start,end=np.flatnonzero(np.diff(np.r_[False,a==0,False])).reshape(-1,2).T
    pad=2+guard
    ok=(end-start>=2)&(end-start<=10)&(start>=pad)&(end+pad<=len(a))
    start,end=start[ok],end[ok]
    flanked=(a[start-2]>0)&(a[end+1]>0)
    return start[flanked],end[flanked]


def match(a,b,guard=0):
    # No held-out middle or post count enters selection.
    start,end=detect(a,guard)
    pad=2+guard
    c=np.r_[0,b.cumsum()]
    z=np.r_[0,(a==0).cumsum()]
    taken=np.zeros(len(a),bool)
    options={}
    pairs=[]
    for i,j in zip(start,end):
        w=j-i
        if w not in options:
            all_k=np.arange(pad,len(a)-w-pad+1)
            active=all_k[z[all_k+w+2]==z[all_k-2]]
            options[w]=(active,c[active-guard]-c[active-pad])
        k,pre=options[w]
        x=c[i-guard]-c[i-pad]
        dt=abs(k-i)
        choices=np.flatnonzero((pre==x)&(dt>=15)&(dt<=500))
        if not len(choices):
            continue
        for q in choices[np.argsort(dt[choices],kind="stable")]:
            h=k[q]
            if taken[h-pad:h+w+pad].any():
                continue
            taken[h-pad:h+w+pad]=True
            pairs.append((x,c[j+pad]-c[j+guard],c[h+w+pad]-c[h+w+guard],
                          c[j]-c[i],c[h+w]-c[h],w,i,h))
            break
    return len(start),pairs


def evaluate(blocks, seed, side, variant, log=None):
    perm=np.random.default_rng(seed).permutation(blocks[0].shape[1])
    detect=perm[side::2]
    n=0
    pairs=[]
    for ib, block in enumerate(blocks):
        a=block[:,detect].sum(1)
        b=block.sum(1)-a
        if variant=="shift":
            a=np.roll(a,175)
        count,vals=match(a,b,int(variant=="guard"))
        n+=count
        pairs.extend(vals)
        if log is not None:
            log.extend((seed,side,ib,*p) for p in vals)
    row=dict(seed=seed,side=side,variant=variant,events=n,pairs=len(pairs),
             per_min=n/len(blocks),valid=False)
    if len(pairs)<20:
        return row
    x,y,control,inside,baseline,w,_,_=np.array(pairs,float).T
    if min(x.std(),y.std(),control.std(),baseline.sum())==0:
        return row
    r1,r2=np.corrcoef([x,y,control])[0,1:]
    row.update(valid=True,off_r=r1,control_r=r2,delta=r1-r2,
               slope_delta=np.dot(x-x.mean(),y-control)/np.dot(x-x.mean(),x-x.mean()),
               ratio=inside.sum()/baseline.sum(),duration_ms=w.mean()*40)
    return row


def analyse(meta,blocks,variants,log=None):
    assert all(x.shape==(1500,meta["units"]) and x.min()>=0 for x in blocks)
    results=[]
    for v in variants:
        folds=[evaluate(blocks,s,h,v,log if v=="main" else None)
               for s in range(901,905) for h in (0,1)]
        valid=[r for r in folds if r["valid"]]
        summary=dict(meta,variant=v,valid_folds=len(valid),folds=folds,
                     per_min=np.mean([r["per_min"] for r in folds]),
                     mean_pairs=np.mean([r["pairs"] for r in folds]))
        if len(valid)>=4:
            for k in ("off_r","control_r","delta","slope_delta","ratio","duration_ms"):
                summary[k]=np.mean([r[k] for r in valid])
        results.append(summary)
    return results


def check():
    a=np.ones(80,int)
    a[10:13]=0
    b=np.full_like(a,2)
    b[13:15]=8
    n,p=match(a,b)
    assert n==len(p)==1 and p[0][:6]==(4,16,4,6,6,3)
    assert match(a,b,1)[1][0][1]==10
    assert not match(a[:13],b[:13])[1]
    assert not match(a[10:],b[10:])[1]


if __name__=="__main__":
    check()
    output,logs=[],{}
    for row in records():
        (meta,blocks),=v1(row,["NREM"])
        log=[]
        r=analyse(meta,blocks,("main","guard","shift"),log)
        logs[row["session"]]=np.asarray(log,dtype=np.int32)
        output.extend(r)
        print(row["session"],meta["blocks"],r[0]["valid_folds"],round(r[0]["mean_pairs"]),
              [round(x.get("delta",np.nan),3) for x in r],round(r[0].get("ratio",np.nan),3),flush=True)
    np.savez_compressed("matched.npz",**logs)
    dump("primary.json",output)
    valid=[r for r in output if r["variant"]=="main" and "delta" in r]
    assert len(output)==39 and len(valid)>=8 and np.mean([r["ratio"]<1 for r in valid])>=.75
    print("Gate passed",len(valid),sha256(Path("matched.npz").read_bytes()).hexdigest())
