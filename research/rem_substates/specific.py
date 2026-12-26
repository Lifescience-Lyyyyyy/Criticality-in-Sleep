"""Exploratory target-specific forecasts. Use a fixed comparison set per target."""
import pandas as pd
from evaluate import forecast

d = pd.read_csv("dates.csv")
rows = []
for (area,order,rule),g in d.groupby(["area","order","rule"]):
    first = g[g.cal].set_index("animal")
    for target in ["observed","bearing","free","equal"]:
        after = g[~g.cal].dropna(subset=[target])
        y = after.groupby("animal")[target].mean()
        assert after.date.gt(after.animal.map(first.date)).all()
        for source in ["observed","bearing","free","equal"]:
            x = first.loc[y.index,source].to_numpy()[None,:]
            base,dx,beta = forecast(x,y.to_numpy())
            pred = base+dx[0]*beta[0]
            for i,mouse in enumerate(y.index):
                test = after.loc[after.animal==mouse,target]
                rows.append(dict(area=area,order=order,rule=rule,source=source,target=target,animal=mouse,
                                 dates=len(test),coefficient=beta[0,i],baseline=abs(test-base[i]).mean(),
                                 mae=abs(test-pred[i]).mean()))
q = pd.DataFrame(rows)
q.to_csv("specific.csv",index=False)
m = q.query("area=='DG' and rule=='first'")
print(m.groupby(["target","order","source"]).mae.mean().unstack().round(5))
