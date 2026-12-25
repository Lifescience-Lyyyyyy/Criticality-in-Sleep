"""Out-of-fold field responses and split population tests. Inputs are chronological 20 s blocks."""
import numpy as np


def center(x):
    return x-x.mean(1,keepdims=True)


def windows(x):
    counts = x.reshape(len(x),4,125,-1)
    return [center(q.mean(2)*25) for q in (counts,counts[:,:,:50],counts[:,:,75:])]


def private(x):
    # Mean single-unit variance minus mean distinct-unit covariance per 20 s.
    y = center(x.astype(float))
    return 625*y.var(axis=2,ddof=1).mean(1)


def folds(n):
    return np.array_split(np.arange(n),3)


def design(ref):
    return ref.reshape(-1,ref.shape[-1])


def gain(y,x,v):
    y = y.mean(2)
    pred, wrong = np.empty_like(y), np.empty_like(y)
    offset = np.roll(x,len(x)//2,axis=0)
    hz,scaled = [],[]
    for test in folds(len(y)):
        tr = np.setdiff1d(np.arange(len(y)),test)
        for ref,out in ((offset,wrong),(x,pred)):
            a = design(ref[tr])
            b = np.linalg.lstsq(a,y[tr].ravel(),rcond=None)[0]
            out[test] = ref[test]@b
        hz.append(b[0]*a[:,0].std())
        scaled.append(hz[-1]/np.sqrt(v[tr].mean()))
    def r2(p):
        return 1-np.sum((y-p)**2)/np.sum(y**2)
    return dict(hz=np.mean(hz),scaled=np.mean(scaled),r2=r2(pred),wrong_r2=r2(wrong))


def projection(y,x):
    # Last axis is the population, with one column per unit.
    parts = folds(len(y))
    residual = [np.empty_like(y),np.empty_like(y)]
    if x is None:
        return (y,y)
    for i,tr in enumerate(parts):
        b = np.linalg.lstsq(design(x[tr]),design(y[tr]),rcond=None)[0]
        for j,out in enumerate(residual):
            test = parts[(i+1+j)%3]
            out[test] = y[test]-x[test]@b
    return residual


def banks(shank):
    a,b = [],[]
    for s in sorted(np.unique(shank),key=lambda k:-np.sum(shank==k)):
        (a if len(a)<=len(b) else b).extend(np.flatnonzero(shank==s))
    return a,b


def weights(n,k,rng,groups=None):
    w = np.zeros((2,n,32))
    for j in range(32):
        if groups is None:
            a,b = rng.permutation(n)[:2*k].reshape(2,k)
        else:
            a,b = [rng.choice(g,k,replace=False) for g in groups]
        w[0,a,j] = 1/k
        w[1,b,j] = 1/k
    assert not np.any(w[0]*w[1]) and np.allclose(w.sum(1),1)
    return w


def matched(a,b):
    # Every column is block centered, so Pearson r is the normalized dot product.
    bnull = np.concatenate([np.roll(b[t],len(t)//2,axis=0) for t in folds(len(b))])
    aa,bb = (np.sum(z*z,axis=(0,1)) for z in (a,b))
    norm = np.sqrt(aa*bb)
    assert np.all(norm>0)
    return np.array([(np.sum(a*q,axis=(0,1))/norm).mean() for q in (b,bnull)])


def correlations(ys,x,w):
    full,early,late = [projection(y,x) for y in ys]
    out = []
    for u,v in [(full,full),(early,late),(late,early)]:
        out.append(np.mean([matched(u[j]@w[0],v[1-j]@w[1]) for j in (0,1)],axis=0))
    (r,null),(gap,shift) = out[0],np.mean(out[1:],axis=0)
    return dict(r=r,null=null,net=r-null,gap=gap,gap_null=shift,gap_net=gap-shift)


def demo():
    rng = np.random.default_rng(405)
    v,z,noise = (center(rng.normal(size=(600,4,1))) for _ in range(3))
    w = weights(12,6,rng)
    data = {}
    for a in ("DG","CA3"):
        y = 2*v+center(rng.normal(size=(600,4,12)))
        fit = gain(y,v,np.ones(len(y)))
        assert abs(fit["hz"]-2*v.std())<.05 and fit["r2"]>.90 and fit["wrong_r2"]<.02
        data[a] = y
    def check(y,x):
        return correlations([y]*3,x,w)["net"]
    clean = check(data["DG"],v)
    local = check(data["DG"]+z,v)
    noisy = check(data["DG"],v+noise)
    assert abs(clean)<.08 and local>.7 and noisy>.7
    assert np.allclose(check(data["DG"],v),check(data["DG"],-v))
    print("Residual r minus shift, clean / extra source / noisy reference:",clean,local,noisy)


if __name__=="__main__":
    demo()
