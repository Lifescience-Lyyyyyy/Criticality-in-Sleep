"""Post-score diagnostic. No fitting. Fractions of total 20 s variance, not bits/s."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from model import projection
from triad import curves,read
from fetch import AREAS,STATES
from dynamics import private,collective

pars=pd.read_csv("coefficients.csv").set_index(["test","area","state"])
rows=[]
for r in json.load(open("sessions.json"))+json.load(open("extra.json")):
    if r["day"]=="repeat":
        continue
    m=r["m"]
    for s in STATES:
        if r["day"]=="extra":
            with np.load(r["asset"]+".npz") as z:
                x={a:z[a+"_"+s] for a in AREAS}
                assert all(sha256(v.tobytes()).hexdigest()==r["arrays"][a+"_"+s] for a,v in x.items())
        else:
            x=read(r,s)
        for a in AREAS:
            p=pars.loc[r["animal"],a,s]
            d=private(p.white,p.fast,p.slow,p.memory,p.unit_osc,p.hz,p.decay)
            c=collective(p.instant,p.B,p.tau,p.local_osc,p.hz,p.decay,p.global_var)
            obs,model={},{}
            for w in (500,125,50):
                A,C,_=curves(x[a],w)
                # mean single-unit variance / m and the distinct-pair part.
                obs[w]=np.array([(A[0]+C[0])/m,(1-1/m)*C[0]])
                model[w]=projection(w)[0]@np.stack([(d+c)/m,(1-1/m)*c],axis=1)
            for k,ref in (("obs",obs),("new",model)):
                for low,high in ((500,125),(125,50),(500,50)):
                    own,pair=(ref[low]-ref[high])/sum(ref[500])
                    total=own+pair
                    assert np.isclose(total,(sum(ref[low])-sum(ref[high]))/sum(ref[500]))
                    if high==125 or low==500:
                        assert total>=-1e-10
                    rows.append(dict(animal=r["animal"],day=r["day"],state=s,area=a,source=k,
                                     span=f"{low//25}-{high//25}",own=own,pair=pair,total=total))
q=pd.DataFrame(rows)
q.to_csv("loss.csv",index=False)
v=q.groupby(["day","state","source","span","area"])[["own","pair","total"]].mean()
v.to_csv("loss_summary.csv")
gap=v.xs("DG",level="area")-v.xs("CA3",level="area")
print("NREM DG-CA3, percentage points")
print((gap.xs("NREM",level="state")*100).round(3).to_string())
print("CA3 20 to 2 s, %")
print((v.xs(("CA3","20-2"),level=["area","span"])*100).round(3).to_string())
