"""Post-hoc, within-recording comparison. No distances, no adjustments to forecasts."""
import json
import numpy as np
import pandas as pd
from compare import read,measure,basis,amplitudes

b=basis(2.)
out=[]
for r in json.load(open("reserved.json")):
    n=r["blocks"]
    if n<12:
        continue
    x=read(r)
    mid=n//2
    parts=[measure({a:z[section] for a,z in x.items()})
           for section in (slice(0,mid),slice(n-mid,n))]
    for i in (0,1):
        d,t,c=amplitudes(parts[i],b)
        D,X,C=amplitudes(parts[1-i],b)
        # No within-region observations on the test half enter the prediction.
        pred=dict(gain=np.sqrt(max(0,d)*max(0,c)),local=max(0,c) if d>=c else max(0,(d+c)/2),
                  zero=0.,direct=max(t,0.))
        errors={k:np.mean((parts[1-i][1]-p*b)**2) for k,p in pred.items()}
        out.append(dict(day=r["day"],animal=r["animal"],asset=r["asset"],train_half=i,
                        n_train=mid,D=d,X=t,C=c,test_X=X,**errors))
q=pd.DataFrame(out)
q.to_csv("halves.csv",index=False)
a=q.groupby(["day","animal","asset"])[["gain","local","direct","zero"]].mean()
u=a.groupby(["day","animal"]).mean()
u.to_csv("halves_animals.csv")
print("Non-positive CA3 estimates in calibration halves",sum(q.C<=0),"/",len(q))
for day,g in u.groupby(level=0):
    print(day,len(g),"gain wins",sum(g.gain<g.local),"RMSE x 1000")
    print((1000*np.sqrt(g.mean())).to_string())
    for i,m in q[q.day==day].groupby("train_half"):
        print("train half",i,(1000*np.sqrt(m.groupby("animal")[["gain","local"]].mean().mean())).round(5).to_dict())
x=pd.read_csv("slow_animals.csv")
x=x[(x.tau_s==2)&(x.model=="gain")].copy()
print("Signed projections grouped by animal; no clipping")
for day,g in x.groupby("day"):
    print(day,"D>C",sum(g.D>g.C),"X>C",sum(g.X>g.C),"X>0",sum(g.X>0),
          "negative determinant",sum(g.D*g.C<g.X**2))
    print((1000*g[["D","X","C"]].mean()).round(5).to_dict())
