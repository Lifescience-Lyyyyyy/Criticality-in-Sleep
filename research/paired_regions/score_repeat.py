"""Frozen predictions from other animals, evaluated on a different day."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from score import NEW, LAGS, STATES, load

if __name__ == "__main__":
    primary = load()
    alt = pd.DataFrame(json.loads(Path("repeat.json").read_bytes())).set_index("id")
    fits = pd.read_csv("repeat_fits.csv").pivot(index="id",columns="order",values="d2")
    assert len(alt)==len(fits)==44
    missing = fits.isna().stack()
    assert list(missing[missing].index)==[("YutaMouse57_DG_REM_matched",5)]
    alt[["d5","d10"]] = fits.loc[alt.index,[5,10]].values
    alt[LAGS] = np.stack(alt.gamma)/(1-1/alt.bins.to_numpy()[:,None])
    per_animal, directions = [], []
    for pair in NEW:
        first = primary[primary.pair==pair]
        idx = pd.MultiIndex.from_product([pair.split("-"),STATES])
        def matrix(d, key):
            cols = LAGS + ["d5","d10"]
            return d[d.model==key].set_index(["area","state"]).loc[idx,cols].values.reshape(2,2,-1)

        for subject in sorted(first.subject.unique()):
            fold = first[first.subject==subject]
            truth = matrix(alt[alt.subject==subject],"matched")
            pred = matrix(fold,"interaction")
            # Ordinary means propagate a missing fit to the whole subject at that order.
            gap, ref = truth[0]-truth[1], pred[0]-pred[1]
            for term,u,v in [("stable",gap.mean(0),ref.mean(0)),
                             ("interaction",gap[1]-gap[0],ref[1]-ref[0])]:
                dot = u[:10] @ v[:10]
                directions.append(dict(pair=pair,subject=subject,term=term,dot=dot,
                                       cosine=dot/np.linalg.norm(u[:10])/np.linalg.norm(v[:10]),
                                       d5=u[-2],d10=u[-1]))
            for model in ("shared","stable","interaction"):
                error = matrix(fold,model)-truth
                mae = abs(error).mean((0,1))
                per_animal.append(dict(pair=pair,subject=subject,model=model,curve=mae[:10].mean(),
                                       d5=mae[-2],d10=mae[-1]))
    for name,rows in [("repeat_errors",per_animal),("repeat_effects",directions)]:
        df = pd.DataFrame(rows)
        df.to_csv(name+".csv",index=False,float_format="%.10g")
        if name=="repeat_errors":
            print(df.groupby(["pair","model"])[["curve","d5","d10"]].mean().to_string())
        else:
            print(df.assign(positive=df["dot"]>0).groupby(["pair","term"])[["positive","cosine"]].mean().to_string())
