"""Exploratory state-specific slopes and paired NREM minus wake forecasts."""
import pandas as pd
import numpy as np
from scorestate import predict,MODELS,KEY,STATES
from scorelag import flips

t = pd.read_csv("features.csv").query("p=='high'")
cols = list(dict.fromkeys(["distance","W",*MODELS["plus"],"early_raw"]))
x = t.set_index(["state",*KEY])[cols]
d = x.loc["NREM"]-x.loc["WAKE"]
d["state"] = "change"
assert len(d)==19
# Unit count is invariant in paired state contrasts.
assert abs(d.log_units).max()<1e-12
rows = []
for group in [*STATES,"change"]:
    sample = t[t.state==group] if group!="change" else d.reset_index()
    for mouse in sample.animal.unique():
        train,test = sample[sample.animal!=mouse],sample[sample.animal==mouse]
        for name,fields in MODELS.items():
            fields = [k for k in fields if group!="change" or k!="log_units"]
            z = predict(train,test,fields,["distance","W"])
            assert np.isfinite(z).all()
            for i,metric in enumerate(["distance","W"]):
                rows.append(dict(animal=mouse,state=group,model=name,metric=metric,
                                 mae=np.mean(abs(z[:,i]-test[metric].values))))
a = pd.DataFrame(rows).pivot(index=["state","metric","animal"],columns="model",values="mae")
a.to_csv("specific_mice.csv")
result = []
for (state,metric),g in a.groupby(level=["state","metric"]):
    diff = g.base-g.plus
    result.append(dict(state=state,metric=metric,**g.mean().to_dict(),
                     wins=sum(diff>0),gain=diff.mean(),p=flips(diff)))
z = pd.DataFrame(result)
z.to_csv("specific.csv",index=False)
print(z.round(5).to_string(index=False))
