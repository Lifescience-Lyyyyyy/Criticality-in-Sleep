"""Plot verified animal contrasts without refitting models."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

A = Path(__file__).parent
R = A/"results"
INK,BLUE,GOLD,GREEN,GREY = "#153548","#18568e","#c85b27","#008271","#677C88"
DAYS = [("first","Primary",BLUE),("repeat","Other date",GOLD)]
plt.rcParams.update({"font.size":10,"text.color":INK,"axes.labelcolor":INK,"axes.titleweight":"bold",
                     "axes.edgecolor":"#b8ccd3","axes.spines.top":False,"axes.spines.right":False,
                     "xtick.color":INK,"ytick.color":INK})


def points(ax,x,y,color):
    ax.scatter(x+np.linspace(-.064,.064,len(y)),y,s=19,c=color,alpha=.52,edgecolors="none")
    ax.hlines(y.mean(),x-.105,x+.105,color=color,lw=3)


def figure():
    t = pd.read_csv(R/"changes.csv").query("order==5 and state=='NREM'")
    fig,(a,b) = plt.subplots(1,2,figsize=(13,5),gridspec_kw={"width_ratios":[1.24,1]})
    fig.subplots_adjust(left=.076,right=.98,top=.73,bottom=.21,wspace=.24)
    fig.text(.045,.925,"NREM    /    Long-lag structure and shared firing both contribute",size=16,weight="bold")
    fig.text(.045,.855,"G measures how much more the DG distance rises than CA3 when centering over 2 s instead of 20 s.  AR(5) estimates.")
    for ax,title in [(a,"A    Which covariance model recovers G?"),(b,"B    Which shared frequencies matter?")]:
        ax.set_title(title,loc="left",pad=12)
        ax.axhline(0,color=GREY,ls="--",lw=.8)
        ax.set_ylabel("Regional contrast G (bits/s)")
    for i,(day,name,col) in enumerate(DAYS):
        q = t[t.day==day].sort_values("animal")
        for j,k in enumerate(["selfshort","own","short","full","observed"]):
            points(a,j+(i-.5)*.31,q[k],col)
        a.plot([],[],color=col,lw=3,label=name)
        xx = np.array([0,1,2])+3.15*i
        u = q[["fast","full","slow"]]
        b.plot(xx,u.T.values,lw=.9,color=col,alpha=.32)
        b.plot(xx,u.mean().values,lw=2.4,color=col,marker="o",ms=5)
    a.set(xticks=range(5),xticklabels=["Self\nshort","Self\nfull","Population\nshort","Population\nfull","Data"])
    a.legend(loc="upper left",ncol=2,frameon=False,fontsize=9)
    b.set(xticks=[0,1,2,3.15,4.15,5.15],xticklabels=["Fast","All","Slow"]*2)
    for ax in (a,b):
        ax.set_ylim(min(a.get_ylim()[0],b.get_ylim()[0],-.045),max(a.get_ylim()[1],b.get_ylim()[1],.47))
    fig.text(.046,.028,"Thin marks show the same seven mice on two dates.   Fast and slow refer to shared power only.   Slow band = 0.05–0.50 Hz.",color=GREY)
    fig.savefig(A/"spectra.png",dpi=165,bbox_inches="tight",pad_inches=.19)


def readout():
    r = pd.read_csv(R/"rates.csv").query("state=='NREM'")
    s = pd.read_csv(R/"held_animals.csv").query("order==5")
    fig,(a,b) = plt.subplots(1,2,figsize=(12.5,5))
    fig.subplots_adjust(left=.08,right=.98,top=.73,bottom=.19,wspace=.23)
    fig.text(.045,.92,"NREM    /    Testing the shared signal on separate neurons",size=16,weight="bold")
    fig.text(.045,.85,"Each mouse is left out when estimating the gain.  Phase controls preserve both spectra and their cross-spectrum.")
    a.set_title("A    Predicting 2 s firing rates",loc="left",pad=12)
    b.set_title("B    Removing predicted rates from the readout",loc="left",pad=12)
    for ax in (a,b):
        ax.axhline(0,color=GREY,lw=.8,ls="--")
    for i,(day,name,col) in enumerate(DAYS):
        for j,(region,model) in enumerate([("DG","wave"),("CA3","wave"),("DG","step"),("CA3","step")]):
            q = r[(r.day==day)&(r.area==region)&(r.model==model)]
            x = j+(i-.5)*.34
            a.bar(x,100*q.data.mean(),width=.29,color=col,label=name if not j else None)
            a.hlines(100*q.phase.mean(),x-.15,x+.15,colors=INK,lw=2.6,label="Phase" if not i and not j else None)
        y = s[s.day==day]
        for k,linestyle in [("data","-"),("phase","--")]:
            m = y[[k,k+"_wave",k+"_step"]].mean()
            b.plot(np.arange(3),m,lw=2,ls=linestyle,color=col,marker="o" if k=="data" else "s",
                   ms=6,markerfacecolor=col if k=="data" else "white",label=("Data" if k=="data" else "Phase") if not i else None)
    a.set(xticks=range(4),xticklabels=["DG\nWave","CA3\nWave","DG\nStep","CA3\nStep"],ylabel="Variance explained (%)")
    a.legend(loc="upper right",frameon=False)
    b.set(xticks=range(3),xticklabels=["Baseline","Remove wave","Remove step"],ylabel="Half-population G (bits/s)",xlim=(-.22,2.22))
    b.legend(frameon=False,ncol=2,loc="upper right")
    b.set_ylim(top=b.get_ylim()[1]*1.22)
    fig.text(.045,.02,"Wave uses all ten 2 s bins within each block.  Step uses a single rate change identified in the separate detector group.",color=GREY)
    fig.savefig(A/"readout.png",dpi=165,bbox_inches="tight",pad_inches=.19)


if __name__=="__main__":
    figure()
    readout()
