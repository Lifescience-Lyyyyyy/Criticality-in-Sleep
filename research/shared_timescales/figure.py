"""Plot component contributions and out-of-region prediction errors."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from score import HERE, R, REGIONS, STATES


def read(name):
    with (R/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


INK, BLUE, SEA, RUST, GOLD = "#142c42", "#425c9d", "#007b73", "#bd482b", "#d7a04b"
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","text.color":INK,
    "xtick.color":INK,"ytick.color":INK,"axes.labelcolor":INK,"axes.titleweight":"bold",
    "axes.titlepad":12,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#bdccd3"})


def draw():
    fig,axes = plt.subplots(2,2,figsize=(13,8.4))
    fig.subplots_adjust(left=.083,right=.975,top=.795,bottom=.11,wspace=.25,hspace=.62)
    fig.text(.048,.944,"What carries over from wakefulness to sleep?",size=18,weight="bold")
    fig.text(.048,.898,"Three held-out regions   /   13 V1 sessions, 11 PoSub mice and 6 CA1 mice.   All states use the same units within each recording.")
    d = {(r["region"],r["state"],r["term"]):r for r in read("diagnostics")}
    for ax,k,title in zip(axes[0],["share","mean200"],["A    Share of population variance","B    Contributions to correlation at 200 ms"]):
        x = np.array([4*i+j for i in range(3) for j in range(3)])
        y = np.zeros(9)
        for term,label,col in [("cross","Across units",SEA),("own","Same unit",BLUE),("between","Between blocks",GOLD)]:
            h = np.array([float(d[g,t,term][k]) for g in REGIONS for t in STATES])
            ax.bar(x,h,bottom=y,width=.78,color=col,label=label)
            y += h
        ax.set_xticks(x,["W","N","R"]*3)
        ax.set_title(title,loc="left")
        ax.set_ylim(0,1.06 if k=="share" else .50)
        for i,g in enumerate(REGIONS):
            ax.text(i*4+1,-.185,g,transform=ax.get_xaxis_transform(),ha="center",weight="bold")
    axes[0,0].legend(frameon=False,ncol=3,loc="upper left",bbox_to_anchor=(-.02,1.40),fontsize=9)
    fig.text(.58,.842,"W    Wake          N    NREM          R    REM",fontsize=9)
    data = {(r["order"],r["model"]):r for r in read("scores") if r["task"]=="sleep"}
    styles = [("template","No calibration","#8c9fae"),("total","Whole curve",RUST),
              ("within","Separate blocks",BLUE),("split","Full split",SEA)]
    for j,p in enumerate(("5","10")):
        ax = axes[1,j]
        for i,(model,label,col) in enumerate(styles):
            values = [float(data[p,model][g]) for g in (*REGIONS,"mae")]
            ax.bar(np.arange(4)+(i-1.5)*.19,values,width=.17,color=col,label=label)
        ax.set_xticks(range(4),[*REGIONS,"Equal mean"])
        ax.set_ylim(bottom=0)
        ax.set_title("CD"[j]+"    Sleep prediction error    /    AR("+p+")",loc="left")
        ax.set_ylabel("Mean absolute error  (bits/s)")
    for ax in axes.flat:
        ax.grid(axis="y",color="#d9e4e9",lw=.7)
        ax.set_axisbelow(True)
    axes[1,0].legend(frameon=False,ncol=4,loc="upper left",bbox_to_anchor=(.40,-.17),fontsize=9)
    fig.savefig(HERE/"transfer.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    draw()
