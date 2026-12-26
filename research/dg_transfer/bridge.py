"""Diagnostic in discovery animals only. Keep old labels or refit at six units."""
import numpy as np
import pandas as pd
from predictchange import paired,TARGET,KEY
from scorestate import predict

d=pd.read_csv("endpoints.csv").query("order=='high'")
a=paired(d.query("group=='train'"),TARGET+["full","marker","early_raw"]).set_index(KEY)
b=paired(pd.read_csv("features.csv").query("p=='high'"),TARGET+["marker"]).set_index(KEY)
assert np.allclose(a.full,b.loc[a.index].marker)
rows=[]
for target,t in (("original",b),("six",a)):
    for marker in ("full","marker","early_raw"):
        v=a[[marker,"state"]].join(t[TARGET]).reset_index()
        for mouse in v.animal.unique():
            tr,te=v[v.animal!=mouse],v[v.animal==mouse]
            z=predict(tr,te,[marker],TARGET)
            m=predict(tr,te,[],TARGET)
            for i,name in enumerate(TARGET):
                loss=np.mean(abs(z[:,i]-te[name].values))
                base=np.mean(abs(m[:,i]-te[name].values))
                rows.append(dict(target=target,marker=marker,metric=name,animal=mouse,
                                 error=loss,base=base,gain=base-loss))
q=pd.DataFrame(rows)
old=pd.read_csv("specific_mice.csv").query("state=='change'").set_index(["metric","animal"])
a=q.query("target=='original' and marker=='full'").set_index(["metric","animal"])
assert np.allclose(a.error,old.loc[a.index,"only"])
q.to_csv("source_bridge.csv",index=False)
print(q.groupby(["target","marker","metric"])[["error","base","gain"]].mean().round(6))

# Comparison on the two known recording layouts, without fitting new coefficients.
from segments import read
probe={q['animal']:q['contacts'][0] for q in read('layout')}
v=pd.read_csv("dates.csv").query("order=='high' and model=='reduced'")
t=v.groupby(["metric","animal"])[["gain","value","forecast","x"]].mean().reset_index()
t["contacts"]=t.animal.map(probe)
assert not t.contacts.isna().any()
t.to_csv("test_mice.csv",index=False)
print(t.round(4).to_string(index=False))
