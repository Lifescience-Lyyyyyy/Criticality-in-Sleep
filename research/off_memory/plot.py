"""Rebuild the figure and the unit-preserving shift comparison."""
from collections import defaultdict
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_off import A, R, read, table

TEAL, RED, INK, BLUE = "#007567", "#bc4a31", "#162e44", "#486da4"
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","text.color":INK,
    "xtick.color":INK,"ytick.color":INK,"axes.labelcolor":INK,"axes.titleweight":"bold",
    "axes.titlepad":11,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#bdccd3"})


def alignment():
    states={r["id"]:r for r in read("states")}
    obs=[]
    for r in read("alignment"):
        st=states[r["id"]]
        avg=np.mean(r["shifted"],0)
        obs.append(dict(region=st["region"],subject=st["subject"],state=st["state"],
                        per_min=r["per_min"],shift_per_min=avg[0],extra_per_min=r["per_min"]-avg[0],
                        rho200=r["rho200"],shift_rho200=avg[1],extra_rho200=r["rho200"]-avg[1]))
    assert len({(r["region"],r["subject"],r["state"]) for r in obs})==90
    table("alignment_states.csv",obs,R)


def figure():
    values=defaultdict(dict)
    with (R/"subjects.csv").open() as f:
        for r in csv.DictReader(f):
            values[r["panel"],r["source"],r["region"],r["condition"],r["metric"]][r["subject"]]=float(r["value"])

    def interval(ax,x,y,col,horizontal=False):
        m=np.mean(y)
        lo,hi=np.quantile(np.random.default_rng(230).choice(y,(5000,len(y))).mean(1),[.025,.975])
        if horizontal:
            ax.plot([lo,hi],[x,x],color=col,lw=2.4)
            ax.plot(m,x,'o',color=col)
        else:
            ax.plot([x,x],[lo,hi],color=col,lw=2.4)
            ax.plot(x,m,'o',color=col)

    fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12,8.1))
    fig.subplots_adjust(left=.09,right=.97,top=.79,bottom=.095,hspace=.60,wspace=.33)
    fig.text(.058,.94,"Population silence and the persistence of firing",size=17,weight="bold")
    fig.text(.058,.892,"A–C    OFF minus matched active interval.     D    Equal-duration state differences.     Bars show 95% bootstrap intervals.",size=10)
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dfe7ea",lw=.7)
    p=("primary","V1","V1")
    tests=["main","guard","shift"]
    for sub in values[*p,"main","delta"]:
        a.plot(range(3),[values[*p,t,"delta"][sub] for t in tests],"o-",ms=3,alpha=.52,color="#8096aa",lw=.85)
    for j,t in enumerate(tests):
        interval(a,j,list(values[*p,t,"delta"].values()),TEAL)
    a.axhline(0,color=INK,lw=.8)
    a.set_xticks(range(3),["Adjacent","40 ms buffer","7 s shift"])
    a.set_ylabel("Difference in correlation")
    a.set_title("A    V1 NREM  /  13 sessions",loc="left")
    for j,t in enumerate(range(0,161,40)):
        interval(b,t,list(values["delay","V1","V1",str(t),"delta"].values()),TEAL)
    b.axhline(0,color=INK,lw=.8)
    b.set_xticks(np.arange(0,161,40))
    b.set(xlabel="Delay of post window  (ms)",ylabel="Difference in correlation")
    b.set_title("B    Same pairs, later readout",loc="left")
    for j,name in enumerate(["reset","gate","constant","continuous","dual"]):
        interval(c,j,list(values["model","simulation",name,"main","delta"].values()),RED,True)
    c.axvline(0,color=INK,lw=.8)
    interval(c,5,list(values[*p,"main","delta"].values()),TEAL,True)
    c.set_yticks(range(6),["Full reset","No reset","Partial","Continuous","Weak gain","V1 data"])
    c.set_xlabel("Difference in correlation")
    c.set_title("C    Calibration with known dynamics",loc="left")
    for src,reg,color in [("V1","V1",TEAL),("000939","PoSub",BLUE),("000552","CA1",RED)]:
        g=("three",src,reg,"REM-NREM")
        x,y=values[*g,"rho200"],values[*g,"d5"]
        d.scatter(list(x.values()),[y[s] for s in x],color=color,alpha=.75,s=25,label=f"{reg}  ({len(x)})")
        d.plot(np.mean(list(x.values())),np.mean(list(y.values())),marker="D",color=color,mec="white",ms=9)
    d.axhline(0,color=INK,lw=.8)
    d.axvline(0,color=INK,lw=.8)
    d.set(xlabel="Change in correlation at 200 ms",ylabel="Change in AR(5) distance  (bits/s)")
    d.legend(frameon=False,fontsize=9)
    d.set_title("D    REM minus NREM  /  diamonds = means",loc="left")
    fig.savefig(A/"off_memory.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    figure()
    if (R/"alignment.json").exists():
        alignment()
