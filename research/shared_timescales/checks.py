"""Exact toy cases for the decomposition, weighting and calibration."""
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/p) for p in ("criticality_dynamics_atlas","method_extension",
                                    "off_memory","synchrony_persistence")]
from extract import separate
from forecast import forecast


def check():
    v = np.arange(16)%2
    cells = np.column_stack([v,v])
    u,c,b = separate([cells,cells+1])
    # Two identical cells. Half the variance is a constant difference between blocks.
    np.testing.assert_allclose(u,.25*(-1.)**np.arange(11))
    np.testing.assert_allclose(c,u)
    np.testing.assert_allclose(b,.5)

    base = np.array([[.4]+[.08]*10,[.5]+[.12]*10,[.1]*11])
    offsets = np.zeros_like(base)
    offsets[:2,1:] = np.array([[.03],[.06]])
    sample = np.array([base+[k*offsets,k*offsets*(np.array([.2,.8,0])[:,None]),k*.5*offsets]
                       for k in (-1,1,1)])
    out = {(m,t): (p,a) for m,_,t,p,a in forecast(sample,[.5,.25,.25],{"test":base+offsets})}
    np.testing.assert_allclose(out["template","Wake"][0],.3)
    np.testing.assert_allclose(out["split","NREM"][1],[.2,.8,0.],atol=1e-12)
    np.testing.assert_allclose(out["split","NREM"][0],.3+.03*.2+.06*.8)
    np.testing.assert_allclose(out["no_cross","NREM"][0],.3+.03*.2)
    np.testing.assert_allclose(out["split","REM"][0],out["total","REM"][0])
    print("Component, weight, calibration and ablation checks passed")


if __name__=="__main__":
    check()
