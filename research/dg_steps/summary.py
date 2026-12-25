"""Check consistency at the animal, not the recording, level."""
import json
import pandas as pd
import numpy as np
from itertools import product

def summarize(d):
    rows=[]
    for cohort,subset in [("external_mice",d[d.cohort.isin(["mouse1695","mouse1880"])]),*d.groupby("cohort")]:
        for mode,t in subset.groupby("mode"):
            for k in ("older","conditional","recent","history"):
                v = t[k].to_numpy()*100
                n = len(v)
                loo = (sum(v)-v)/(n-1)
                row=dict(cohort=cohort,mode=mode,term=k,n=n,mean=v.mean(),median=np.median(v),
                         positive=int((v>0).sum()),loo_min=loo.min(),loo_max=loo.max())
                if (cohort,mode,k)==("external_mice","main","older"):
                    null=np.array(list(product([-1,1],repeat=n)))@v
                    row["p_exploratory"]=np.mean(abs(null)>=abs(v.sum())-1.e-10)
                rows.append(row)
    return pd.DataFrame(rows)


def long_check():
    # Does inactivity in a small third of DG also coincide with less firing in the other neurons?
    from sensitivity import silence
    rows = []
    for r in json.load(open("selected.json")):
        if r["area"]!="DG": continue
        with np.load(r["asset"]+".npz") as z:
            x = z["counts"]
        rng = np.random.default_rng(7700+int(r["asset"][:8],16))
        for h in sorted(set([5,min(12,x.shape[2]//3)])):
            total = np.zeros(3)
            for _ in range(12):
                ids=rng.permutation(x.shape[-1])
                mark=silence(x[:,:,ids[:h]].sum(2))[-1]
                other=x[:,:,ids[h:]].mean(2)
                expected=other.reshape(len(x),10,50).mean(2)*mark.reshape(len(x),10,50).sum(2)
                total += [mark.mean(),(mark*other).sum(),expected.sum()]
            rows.append(dict(asset=r["asset"],animal=r["animal"],h=h,occupancy=total[0]/12,
                             expected=total[2],observed=total[1]))
    s=pd.DataFrame(rows)
    s.to_csv("long_checks.csv",index=False,float_format="%.12g")
    q=s[s.h==5].groupby("animal")[["observed","expected","occupancy"]].sum()
    print("5-unit long silence, mean fraction of expected and number below one",
          (q.observed/q.expected).mean(),sum(q.observed<q.expected))

if __name__=="__main__":
    long_check()
    t = pd.read_csv("ca_animals.csv")
    s=summarize(t)
    print(s[s.term=="older"].round(5).to_string(index=False))
    print(s[(s.term=="conditional")&(s["mode"]=="main")].round(5))
    s.to_csv("ca_summary.csv",index=False,float_format="%.12g")
