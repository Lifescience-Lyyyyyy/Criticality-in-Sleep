"""Small exact test of the rotation expectation used on Colab."""
from itertools import product
import sys
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/name) for name in ("criticality_dynamics_atlas","method_extension","off_memory")]
from transfer import rotation_cov, fit_shape, LAGS
from recovery import feedback, estimate


def check():
    x=np.arange(36).reshape(2,6,3)%5
    # Include between-block offsets, keep 11 lags available.
    x=np.repeat(x,2,axis=1)
    x[1]+=2
    joint,separate=rotation_cov(x)
    y=x.sum(2).astype(float)
    y-=y.mean()
    np.testing.assert_allclose(joint,[(y*np.roll(y,i,axis=1)).mean() for i in range(11)],atol=1e-11)
    # Relative rotations suffice because a common rotation preserves circular covariance.
    tmp=[]
    for i,j in product(range(12),repeat=2):
        a=x[:,:,0]+np.roll(x[:,:,1],i,1)+np.roll(x[:,:,2],j,1)
        y=a-a.mean()
        tmp.append([(y*np.roll(y,k,axis=1)).mean() for k in range(11)])
    np.testing.assert_allclose(separate,np.mean(tmp,0),atol=1e-11)
    for mode,curve in [("single",.8**LAGS),("mixture",.4*np.exp(-LAGS)+.6*np.exp(-LAGS/30))]:
        pred,_=fit_shape(.65,.65*curve[:2],mode)
        np.testing.assert_allclose(pred,curve,atol=1e-5)
    curve=.7*feedback((.4,.6,-.5))
    pred,_=estimate(np.r_[.7,curve[:4]],"feedback")
    np.testing.assert_allclose(pred,curve,atol=1e-6)
    print("Exact rotation and model checks passed")


if __name__=="__main__":
    check()
