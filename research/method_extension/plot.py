"""Build the two figures and model summaries from the archived CSV/JSON files."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit import HERE, R, describe, table

NAVY, TEAL, ORANGE, BLUE, GOLD = "#14304a", "#007c70", "#c04b2c", "#4168a3", "#a07016"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": NAVY,
    "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY, "axes.titlepad": 12,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bdc9cf", "axes.axisbelow": True, "legend.frameon": False})


def read(name):
    with (R/name).open() as f:
        return list(csv.DictReader(f))


def save(fig, title, note, name):
    fig.text(.055,.942,title,fontsize=17,weight="bold")
    fig.text(.055,.893,note,fontsize=10)
    fig.subplots_adjust(left=.09,right=.975,top=.79,bottom=.10,wspace=.36,hspace=.64)
    for ax in fig.axes:
        ax.grid(axis="y",color="#dfe7ea",lw=.7)
    (HERE/"figures").mkdir(exist_ok=True)
    fig.savefig(HERE/f"figures/{name}.png",dpi=180)
    plt.close(fig)


def methods():
    c = {(r["variant"],int(r["order"])):r for r in read("controls.csv")}
    e = {(r["group"],r["variant"],int(r["width"]),int(r["order"])):r for r in read("contrasts.csv")}
    fig, ((a,b),(d,h)) = plt.subplots(2,2,figsize=(12,8))
    for p,col,dx in [(5,TEAL,-.08),(10,BLUE,.08)]:
        pts = [c[k,p] for k in ("skew","burst","slow05","slow1","clean_hp4")]
        m,lo,hi = (np.array([float(r[k]) for r in pts]) for k in ("mean","low","high"))
        a.errorbar(np.arange(5)+dx,m,[m-lo,hi-m],fmt="o",capsize=3,color=col,label=f"AR({p})")
        pts = [c[k,p] for k in ("tau80","gauss","tau800")]
        b.plot([80,240,800],[float(r["level"]) for r in pts],"o-",color=col,label=f"AR({p})")
        b.plot([80,240,800],[float(r["clean_target"]) for r in pts],"x",color=NAVY,ms=9)
    a.axhline(0,color=NAVY,lw=.8)
    a.set_xticks(range(5),["Skew","Burst","Slow ×½","Slow ×1","HP4 alone"])
    a.set_ylabel("Change vs clean AR(1)  (bits/s)")
    a.set_title("A    Slow drive shifts the estimate",loc="left")
    a.legend(loc="lower left")
    b.set(xscale="log",xlabel="AR(1) decay time  (ms)",ylabel="Distance  (bits/s)")
    b.set_xticks([80,240,800],["80","240","800"])
    b.minorticks_off()
    b.set_title("B    True autocorrelation matters",loc="left")
    b.plot([],[],"x",color=NAVY,label="Exact covariance")
    b.legend()
    for g,color,label,dx in [("V1_full",TEAL,"V1 first",-.07),("V1_late",BLUE,"V1 last",.07)]:
        pts = [e[g,k,40,5] for k in ("raw","phase","rank","hp20","hp4")]
        m,lo,hi = (np.array([float(r[k]) for r in pts]) for k in ("mean","low","high"))
        d.errorbar(np.arange(5)+dx,m,[m-lo,hi-m],fmt="o",capsize=3,color=color,label=label)
    d.set_xticks(range(5),["Raw","Phase","Ranks","HP20","HP4"])
    d.set_ylim(0,3.15)
    d.set_title("C    V1 retains a positive contrast",loc="left")
    d.set_ylabel("NREM − wake, AR(5)  (bits/s)")
    d.legend(loc="lower left",ncol=2)
    for g,color,label,stat in [("V1_full",TEAL,"V1 first","mean"),("V1_late",BLUE,"V1 last","mean"),
                               ("Bugnon68",ORANGE,"Bugnon 68","median")]:
        for orders,style in [((5,5,5),"-"),((10,5,2),"--")]:
            y = [float(e[g,"raw",w,p][stat]) for w,p in zip((40,80,200),orders)]
            h.plot(range(3),y,"o"+style,color=color,label=label if style=="-" else None)
    h.axhline(0,color=NAVY,lw=.8)
    h.set_xticks(range(3),["40","80","200"])
    h.set(xlabel="Bin width  (ms)",ylabel="Sleep − wake  (bits/s)")
    h.set_title("D    Fixed order vs fixed history",loc="left")
    h.legend(loc="lower right",fontsize=9)
    save(fig,"What moves the estimated distance?",
         "A–C   Paired means. Bars show 95% bootstrap intervals.     D   Solid = AR(5), dashed = 400 ms history. Bugnon uses a subsample median.",
         "methods")


def model_summary():
    rng = np.random.default_rng(74)
    fits = {(r["id"],int(r["order"])):float(r["d2"]) for r in read("model_fits.csv") if r["d2"]}
    levels, acf, dist, events = defaultdict(list), defaultdict(list), defaultdict(dict), defaultdict(list)
    for batch in ("method","model"):
        for r in json.loads((R/f"{batch}.json").read_bytes()):
            g = r["group"]
            if g not in ("model","V1_full","V1_late"):
                continue
            name = r["state"] if g=="model" else g+"_"+r["state"]
            if r["variant"]=="raw" and r["width_ms"]==40:
                rho = np.array(r["gamma"])*r["bins"]/(r["bins"]-1)
                acf[name].append(rho)
                levels[name].append([r["mean"],r["variance"]/r["mean"],rho[0],rho[4],rho[6],r["tau_ms"],r["tau_capped"]])
            if g=="model":
                for p in (5,r["alternate_order"]):
                    if (r["id"],p) in fits:
                        dist[name,r["variant"],r["width_ms"],p][r["sample"]] = fits[r["id"],p]
    for r in json.loads((R/"flanks.json").read_bytes()):
        name = r["group"]
        if name.startswith("V1"):
            name += "_sleep"
        if r["flank_r"] is not None:
            events[name].append(r["flank_r"])
    columns = ["mean_count","fano","rho40","rho200","rho280","integral_ms","capped_share"]
    table("dynamics.csv",[dict(state=k,n=len(v),**dict(zip(columns,np.mean(v,axis=0))),
         flank_n=len(events[k]), flank_median=np.median(events[k]) if events[k] else None)
         for k,v in levels.items()])
    stats = []
    for (name,v,w,p),data in sorted(dist.items()):
        if name=="wake":
            continue
        for base in ("wake","gate","wake12"):
            if base=="gate" and name not in ("dual","reset") or (base,v,w,p) not in dist:
                continue
            if base == "wake12" and name=="wake12":
                continue
            ref = dist[base,v,w,p]
            pair = sorted(data.keys() & ref.keys())
            delta = [data[i]-ref[i] for i in pair]
            stats.append(dict(state=name,base=base,variant=v,width=w,order=p,
                              level=np.mean([data[i] for i in pair]),**describe(delta,rng)))
    table("model_contrasts.csv",stats)
    return acf, events, stats


def model_plot():
    acf, events, stats = model_summary()
    fig, ((a,b),(d,h)) = plt.subplots(2,2,figsize=(12,8))
    labels = {"V1_full_sleep":("First",NAVY),"V1_late_sleep":("Last",BLUE),
              "gate":("Gate",GOLD),"dual":("Dual",TEAL),"reset":("Reset",ORANGE)}
    for k,(label,color) in labels.items():
        empirical = k.startswith("V1")
        a.plot(np.arange(40,401,40),np.mean(acf[k],axis=0),"-o" if empirical else "--",color=color,
               label=label,ms=3)
        x = len(b.collections)
        y = sorted(events[k])
        b.scatter(x+np.linspace(-.11,.11,len(y)),y,s=16,color=color,alpha=.64)
        b.plot([x-.22,x+.22],[np.median(y)]*2,color=color,lw=2.7)
    a.axhline(0,lw=.8,color=NAVY)
    a.set_title("A    NREM autocorrelation",loc="left")
    a.set(xlabel="Lag  (ms)",ylabel="Population count correlation")
    a.legend(loc="upper right",ncol=2,fontsize=9)
    b.set_title("B    Memory across low activity",loc="left")
    b.set_xticks(range(5),[s for s,c in labels.values()])
    b.axhline(0,lw=.8,color=NAVY)
    b.set_ylabel("Pre / post count correlation")
    controls = ["weak","gate","dual","reset"]
    for p,col,dx in [(5,TEAL,-.07),(10,BLUE,.07)]:
        pts = {r["state"]:r for r in stats if r["order"]==p and r["base"]=="wake"
               and r["width"]==40 and r["variant"]=="raw"}
        m,lo,hi = (np.array([pts[name][k] for name in controls]) for k in ("mean","low","high"))
        d.errorbar(np.arange(4)+dx,m,[m-lo,hi-m],fmt="o",capsize=4,color=col,label=f"AR({p})")
        z = [float(r["mean"]) for r in read("contrasts.csv") if int(r["order"])==p
             and r["group"].startswith("V1") and r["width"]=="40" and r["variant"]=="raw"]
        d.axhspan(min(z),max(z),color=col,alpha=.1)
    d.set_xticks(range(4),["Weak","Gate","Dual","Reset"])
    d.set_ylabel("Change vs wake  (bits/s)")
    d.set_title("C    Distance with equal expected rates",loc="left")
    d.legend(ncol=2,fontsize=9)
    for k,(name,col) in labels.items():
        if k.startswith("V1"):
            pts = [r for r in read("contrasts.csv") if r["group"]==k[:-6] and r["variant"]=="raw"]
        else:
            pts = [r for r in stats if r["state"]==k and r["base"]=="wake" and r["variant"]=="raw"]
        y = {int(r["width"]):float(r["mean"]) for r in pts if int(r["width"])*int(r["order"])==400}
        h.plot(range(3),[y[w] for w in (40,80,200)],"-o" if k.startswith("V1") else "--o",color=col,label=name)
    h.set_xticks(range(3),["40","80","200"])
    h.set(xlabel="Bin width  (ms)",ylabel="Change vs wake  (bits/s)")
    h.set_title("D    Prediction at fixed 400 ms history",loc="left")
    save(fig,"Does a quiet interval erase population memory?",
         "First / last = 13 V1 sessions. Model = 20 paired seeds.    B   Bars are medians.    C   95% bootstrap intervals. Bands span V1 window means.",
         "model")


def follow_up():
    rows = json.loads((R/"partial.json").read_bytes())
    f = {(r["id"], int(r["order"])):float(r["d2"]) for r in read("partial_fits.csv") if r["d2"]}
    checks = json.loads((R/"split.json").read_bytes())
    prev = {(r["group"],r["sample"]):r["flank_r"] for r in json.loads((R/"flanks.json").read_bytes())}
    grouped, summary = defaultdict(list), []
    for r in checks:
        if r["group"].startswith("V1"):
            assert abs(r["all"]["flank_r"]-prev[r["group"],r["sample"]]) < 1e-10
        grouped[r["group"]].append(r)
    for name, obs in grouped.items():
        full = [r["all"]["flank_r"] for r in obs]
        pairs = [r for r in obs if all(r[k]["flank_r"] is not None for k in ("long","short"))]
        s, l = (np.array([r[k]["flank_r"] for r in pairs]) for k in ("short","long"))
        summary.append(dict(state=name, n=len(obs), overall=np.median(full), paired=len(s),
                            short=np.median(s), long=np.median(l), median_difference=np.median(l-s),
                            negative=int(sum(l<s))))
    table("split_summary.csv",summary)
    summary = []
    rng = np.random.default_rng(91)
    for name in ("continuous","constant","duration"):
        obs = [r for r in rows if r["state"]==name]
        for p in (5,10):
            x = [f[r["id"],p]-f[r["id"].replace(name,"wake"),p] for r in obs]
            y = np.mean([np.array(r["gamma"])*r["bins"]/(r["bins"]-1) for r in obs],axis=0)
            summary.append(dict(state=name,order=p,fano=np.mean([r["variance"]/r["mean"] for r in obs]),
                                rho40=y[0],rho200=y[4],rho280=y[6],tau_ms=np.mean([r["tau_ms"] for r in obs]),
                                **describe(x,rng)))
    table("partial_contrasts.csv",summary)


if __name__ == "__main__":
    methods()
    model_plot()
    follow_up()
