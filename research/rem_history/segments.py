"""Stage 1. Reproducibility and short-memory controls, all arrays remain on Colab."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.signal import lfilter
from partition import phase, regress, extend, read, digest

KEY = ["animal","date"]
TIMES = (20,5,2)
N = 500


def population(x,m):
    # Preserve the matched-size expectation from the original estimator.
    out = []
    for sec in TIMES:
        n,t,k = x.shape
        v = x.reshape(n,-1,sec*25,k)
        z = np.fft.rfft((v-v.mean(2,keepdims=True)).reshape(x.shape),axis=1)/t
        own = (abs(z)**2).mean(2)
        pair = (k*abs(z.mean(2))**2-own)/(k-1)
        out.append(np.fft.irfft(pair+(own-pair)/m,axis=1)[:,:51]*t)
    return np.stack(out,axis=1)


def project(C,seconds):
    # Exact covariance under segment centring and within-block circular products.
    w = seconds*25
    def rows(x):
        v = x.reshape(N,-1,w)
        return (v-v.mean(2,keepdims=True)).reshape(N,N)
    a = rows(rows(C).T)
    i = np.arange(N)
    return a[i,(i+np.arange(51)[:,None])%N].mean(1)


def gamma(c,n):
    return c[...,1:]/c[...,:1]*(1-1/(N*n))


def excess(c,n):
    g = gamma(c,n)[...,:10]
    if g.ndim==1:
        return g[5:]-extend(g)[5:]
    return np.stack([a[5:]-extend(a)[5:] for a in g])


def jack(c):
    n = len(c)
    x = excess(c.mean(0),n)
    leave = (c.sum(0)-c)/(n-1)
    return n*x-(n-1)*excess(leave,n-1).mean(0)


def short_null(c,rng):
    # Fit a short process only to the 20 s covariance. Start each simulated block
    # in the stationary distribution, then impose the actual 5 s and 2 s windows.
    n = len(c)
    g = gamma(c[:,0].mean(0),n)[:5]
    R = toeplitz(np.r_[1.,g[:4]])
    a = np.linalg.solve(R,g)
    kernel = np.r_[1.,-a]
    assert abs(np.roots(kernel)).max()<1
    r = np.zeros(N)
    r[:6] = np.r_[1.,g]
    for i in range(6,N):
        r[i] = a@r[i-5:i][::-1]
    C = toeplitz(r)
    e = rng.standard_normal((100,n,N))*np.sqrt(1-g@a)
    init = rng.standard_normal((100,n,5))@np.linalg.cholesky(R).T
    e[:,:,:5] = lfilter(kernel,[1],init,axis=2)
    sim = lfilter([1],kernel,e,axis=2)
    assert np.allclose(sim[:,:,:5],init)
    out = {}
    for sec in (5,2):
        v = sim.reshape(100,n,-1,sec*25)
        y = (v-v.mean(3,keepdims=True)).reshape(sim.shape)
        power = (abs(np.fft.rfft(y,axis=2))**2).mean(1)
        sample = excess(np.fft.irfft(power,axis=1)[:,:11]/N,n)
        analytic = excess(project(C,sec),n)
        out[sec] = (analytic,sample)
    return out


def summarize(data):
    df = pd.DataFrame(data)
    df.to_csv("lags.csv",index=False)
    rows = []
    for key,g in df.groupby(["area","split","seconds","correction"]):
        a,b = g.early,g.late
        u = g.assign(cross=a*b,noise=(a-b)**2/2,energy=(a*a+b*b)/2)
        animal = u.groupby(KEY)[["cross","noise","energy"]].mean().groupby("animal").mean()
        assert np.allclose(animal.cross+animal.noise,animal.energy)
        # Centre the two halves separately by the common population shape.
        shapes = g.groupby(KEY+["lag"])[["early","late"]].mean().groupby(["animal","lag"]).mean()
        z = shapes-shapes.groupby("lag").transform("mean")
        signs = np.array(list(product([-1,1],repeat=len(animal))))
        s = animal.cross
        rows.append(dict(zip(["area","split","seconds","correction"],key),
                         signal=s.mean(),noise=animal.noise.mean(),energy=animal.energy.mean(),
                         animal_shape=(z.early*z.late).mean()*7/6,positive=int((s>0).sum()),
                         p=np.mean(abs(signs@s.to_numpy())>=abs(s.sum())-1e-14),
                         omit_min=(s.sum()-s.max())/6,omit_max=(s.sum()-s.min())/6))
    t = pd.DataFrame(rows)
    q = t.query("split=='chronological' and correction=='none'").sort_values("p")
    t.loc[q.index,"holm"] = np.minimum(1,np.maximum.accumulate(q.p.values*np.arange(4,0,-1)))
    t.to_csv("replication.csv",index=False)
    print(t.loc[q.index,["area","seconds","signal","positive","holm"]].to_string(index=False))
    assert q[q.area=="CA3"].positive.max()>=5


def features(y,local,peer):
    # All predictors except peer at lag zero precede the response.
    def lag(x,a,b):
        return [x[:,50-i:N-i] for i in range(a,b+1)]
    fast = lag(y,1,5)+lag(local,1,5)+lag(peer,0,15)
    for x in (y,local,peer):
        s = np.cumsum(np.column_stack([np.zeros(len(x)),x]),axis=1)
        fast.extend([(s[:,50:N]-s[:,50-k:N-k])/k for k in (15,50)])
    return np.stack(fast,axis=2),np.stack(lag(local,6,10),axis=2),y[:,50:]


def local_test(x,peer,cut):
    trials = []
    for i in (0,1):
        a,b,y = features(x[:,:,i::2].mean(2),x[:,:,1-i::2].mean(2),peer.mean(2))
        for rev in (False,True):
            train = (np.arange(len(y))<cut)^rev
            target = y[train].ravel()
            mu = target.mean()
            row = {}
            for name,f in [("base",a),("local",np.dstack([a,b]))]:
                X = f[train].reshape(-1,f.shape[2])
                mean,sd = X.mean(0),X.std(0)
                X = (X-mean)/sd
                beta = np.linalg.solve(X.T@X+.01*len(X)*np.eye(X.shape[1]),X.T@(target-mu))
                def loss(test):
                    pred = ((test-mean)/sd)@beta+mu
                    return np.mean((y[~train]-pred)**2)
                row[name] = loss(f[~train])
                if name=="local":
                    row["shift"] = loss(np.dstack([a[~train],np.roll(b[~train],1,axis=0)]))
            trials.append([1-row[k]/row["base"] for k in ("local","shift")])
    return np.mean(trials,axis=0)

def run():
    rng = np.random.default_rng(501117)
    prior = {q["id"]:q for q in read("space")}
    w = pd.read_csv("profiles.csv").query("rule=='both'")
    old = w.set_index(["asset","area","seconds"]).id
    src = {q["asset"]:q for q in read("verified") if q["state"]=="REM"}
    errors,rows,units,bias = [],[],[],[]
    for r in w.drop_duplicates("asset").itertuples():
        uid = r.asset
        meta = dict(asset=uid,animal=r.animal,date=r.date)
        n,m = src[uid]["blocks"],src[uid]["m"]
        with np.load(uid+".npz") as z:
            assert all(digest(z[k])==src[uid][k] for k in ("DG","CA3","field"))
            ix = np.argsort(z["starts"])
            assert np.diff(z["starts"][ix]).min()>=20-1e-7
            p = phase(z["field"][ix])
            counts = {a:z[a][ix].astype(float) for a in ("CA3","DG")}
        cut = (n+1)//2
        for area,x in counts.items():
            c = population(x,m)
            for j,sec in enumerate((5,2),1):
                g = gamma(c[:,j].mean(0),n)[:10]
                errors.append(abs(g-prior[old[uid,area,sec]]["gamma"]).max())
        cache,clean = {},{}
        for area,x in counts.items():
            for split in ("chronological","interleaved","raw"):
                groups = np.array_split(np.arange(n),2) if split!="interleaved" else (np.arange(0,n,2),np.arange(1,n,2))
                samples = []
                series = []
                for idx in groups:
                    v = x[idx]
                    if split!="raw":
                        v = regress(v,p[idx],np.arange(len(idx))%2==1)
                    series.append(v)
                    samples.append(population(v,m))
                if split=="chronological":
                    clean[area] = np.concatenate(series)
                    control = [short_null(c,rng) for c in samples]
                    cache[area] = np.stack([c.mean(0) for c in samples])
                for j,sec in enumerate((5,2),1):
                    a = np.array([excess(c[:,j].mean(0),len(c)) for c in samples])
                    variants = {"none":a}
                    if split=="chronological":
                        pop = np.array([q[sec][0] for q in control])
                        sim = np.array([q[sec][1] for q in control])
                        jackknife = np.array([jack(c[:,j]) for c in samples])
                        variants.update(jack=jackknife,centred=a-pop,simulation=a-sim.mean(1),
                                        jack_centred=jackknife-pop,expected=pop)
                        bias.append(dict(meta,area=area,seconds=sec,centering_ms=np.mean(pop**2),
                                         finite_ms=np.mean((sim.mean(1)-pop)**2),null_var=sim.var(1,ddof=1).mean(),
                                         jack_ms=np.mean((jackknife-a)**2),null_power=np.mean(sim[0]*sim[1])))
                    for name,v in variants.items():
                        for k,(left,right) in enumerate(v.T,6):
                            rows.append(dict(meta,area=area,split=split,seconds=sec,correction=name,
                                             lag=k,early=left,late=right))
        for a,b in (("CA3","DG"),("DG","CA3")):
            u,v = local_test(clean[a],clean[b],cut)
            units.append(dict(meta,area=a,local=u,shift=v,over_shift=u-v))
        np.savez(uid+"_split.npz",**cache)
    assert len(errors)==80 and max(errors)<1e-9
    print("old profiles",len(errors),max(errors))
    pd.DataFrame(units).to_csv("pools.csv",index=False)
    pd.DataFrame(bias).to_csv("bias.csv",index=False)
    summarize(rows)


if __name__=="__main__":
    run()
