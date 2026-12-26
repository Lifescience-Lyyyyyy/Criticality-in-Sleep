"""Post hoc mouse influence for the paired single-predictor result."""
import numpy as np
import pandas as pd
from scorestate import predict
from scorelag import flips

metrics = ["distance","W"]
d = pd.read_csv("features.csv").query("p=='high'").set_index(["state","animal","date"])
cols = ["marker"]+metrics
b = (d.loc["NREM",cols]-d.loc["WAKE",cols]).reset_index()
b["state"] = "change"
rows = []
for omit in ["none",*sorted(b.animal.unique())]:
    u = b[b.animal!=omit]
    for animal in u.animal.unique():
        train = u[u.animal!=animal]
        test = u[u.animal==animal]
        mean = predict(train,test,[],metrics)
        z = predict(train,test,["marker"],metrics)
        for j,name in enumerate(metrics):
            truth = test[name].values
            base = np.mean(abs(truth-mean[:,j]))
            loss = np.mean(abs(truth-z[:,j]))
            slope = (z[-1,j]-z[0,j])/(test.marker.iloc[-1]-test.marker.iloc[0])
            rows.append(dict(metric=name,omit=omit,animal=animal,base=base,error=loss,gain=base-loss,slope=slope))
q = pd.DataFrame(rows)
q.to_csv("influence.csv",index=False)
old = pd.read_csv("specific_mice.csv").query("state=='change'").set_index(["metric","animal"])
for k,r in q.groupby("metric"):
    a = r[r.omit=="none"].set_index("animal")
    assert np.allclose(a.error,old.loc[k].loc[a.index,"only"])
    drop = r[r.omit!="none"].groupby("omit").gain.mean()
    print(k,"gain",a.gain.mean(),"wins",(a.gain>0).sum(),"p",flips(a.gain),
          "refit range",drop.min(),drop.max(),"slope range",a.slope.min(),a.slope.max())
