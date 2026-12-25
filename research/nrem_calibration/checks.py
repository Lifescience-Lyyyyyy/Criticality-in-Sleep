"""Check data separation with sentinel measurements."""
import numpy as np
from calibrate import REGIONS, designs


def check():
    ids = {g:["a","b","c","d"] for g in REGIONS}
    data = {g:np.full((4,2,10),float(i)) for i,g in enumerate(REGIONS)}
    def selected():
        return {(t,m):x for g,c,t,m,x in designs(ids,data) if g=="V1" and c==("a","b")}
    prev = selected()
    np.testing.assert_allclose(prev["NREM","nrem"],.75)
    data["V1"][2:] += 1000
    again = selected()
    for k in prev:
        np.testing.assert_array_equal(prev[k],again[k])
    data["V1"][:2,1] += 2
    changed = selected()
    for k in prev:
        np.testing.assert_allclose(changed[k],prev[k]+(k[1]=="rem"))
    print("No target test leakage, NREM forecasts unchanged under REM perturbation")


if __name__=="__main__":
    check()
