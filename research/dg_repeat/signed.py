"""Sensitivity to the nonnegative transfer rule. No replicate outcomes read."""
import numpy as np
import pandas as pd

keys=["order","metric","animal"]
a=pd.read_csv("attribution.csv").query("group=='test'").sort_values("date").drop_duplicates(keys)
f=pd.read_csv("frozen.csv").set_index(keys)
a=a.set_index(keys).loc[f.index]
assert (a.date==f.initial_date).all()
coef=pd.read_csv("coefficients.csv").set_index(["order","metric","term"])
out=f[["initial_date"]].copy()
for term,label in [("residual","D"),("shared","H")]:
    c=coef.xs(term,level="term").loc[a.index.droplevel(-1)].set_axis(a.index)
    out["base_"+label]=c.later
    out["signed_"+label]=c.later+c.slope*(a[term]-c.initial)
    assert np.allclose(f["predicted_"+label],c.later+c.transfer*(a[term]-c.initial))
out["signed"]=out.signed_D+out.signed_H+f.rate_mean
out.to_csv("signed.csv")
print("Fixed signed predictions",len(out))
