"""Independent functional checks with artificial second moments, not simulated neurons."""
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from components import T,L,intervention


def main():
    rng=np.random.default_rng(47220)
    n,m=240,10
    def repeat(rate):
        return np.repeat(rate,L,axis=1)
    x=rng.standard_normal((n,T,m))
    ref=rng.standard_normal((n,T//L))
    ref-=ref.mean(1,keepdims=True)
    local=rng.standard_normal((n,T//L,1))
    own=rng.standard_normal((n,T//L,m))
    cases={"white":(x,0),"shared":(x+.12*repeat(ref)[:,:,None],.12/(.12**2+1/(m*L))**.5),
           "unit":(x+.36*repeat(own),0),"local":(x+.12*repeat(local),0),
           "time":(lfilter([1],[1,-.55],x,axis=1),0)}
    out=[]
    for label,(v,b) in cases.items():
        g,_=intervention(v-v.mean(1,keepdims=True),ref,m,b)
        a={k:float(np.linalg.norm(g[f"m{1<<i:02d}"]-g["m00"])) for i,k in enumerate(["shared","unit","local","time"])}
        if label=="white":
            assert max(a.values())<.03
        else:
            assert max(a,key=a.get)==label
        out.append(dict(case=label,**a))
    t=pd.DataFrame(out)
    print(t.round(5).to_string(index=False))
    t.to_csv("synthetic.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    main()
