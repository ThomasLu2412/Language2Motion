"""Draw publication-ready static plots from the archived data."""
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
data=root/"evaluation"
figures=root/"assets/figures"
blue,teal,orange,gray = "#315c9c","#17847c","#ca6b30","#8391a5"
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.labelcolor":"#253349","text.color":"#253349",
                     "axes.edgecolor":"#a4b3c2","axes.grid":True,"axes.axisbelow":True,
                     "grid.linewidth":.6,"grid.color":"#dee6ee","svg.fonttype":"none"})
def read_csv(name): return list(csv.DictReader((data/name).open()))
def make(title,note,n=1):
    fig,axes=plt.subplots(1,n,figsize=(12,6.75),layout=None,squeeze=False)
    fig.subplots_adjust(left=.10,right=.955,bottom=.17,top=.77,wspace=.40)
    fig.text(.095,.929,title,fontsize=22,weight="bold")
    fig.text(.095,.863,note,fontsize=11,color="#4d6077")
    return fig,axes[0]
def save(fig,stem):
    for format in ("png","svg"): fig.savefig(figures/f"{stem}.{format}",dpi=192,facecolor="white")
    plt.close(fig)
def bars(ax,labels,values,colors,form="{:.0f}", baseline=0):
    items=ax.bar(labels,values,color=colors,width=.56)
    ax.bar_label(items,labels=[form.format(x) for x in values],padding=5,fontweight="bold")
    ax.set_ylim(baseline,max(values)*1.20 if max(values)>0 else 1)
    ax.xaxis.grid(False)
a=[r for r in read_csv("nlp-fair-ablation.csv") if r["split"]=="all"]
fig,axs=make("DistilBERT expands executable coverage","T0 + E-final  ·  761 fixed regression entries  ·  same execution contract",2)
names=["Rules","Neural","Hybrid"]
bars(axs[0],names,[int(r["correct_plan"]) for r in a],[gray,blue,teal])
bars(axs[1],names,[int(r["incorrect_plan"]) for r in a],[gray,blue,teal])
axs[0].set_ylabel("Correct executable plans")
axs[1].set_ylabel("Incorrect plans issued")
save(fig,"chart-nlp-ablation")

rows=read_csv("motion-fusion-seams.csv")
fig,axs=make("Boundary fusion pulls seam spikes toward baseline","12 tasks × 2 seeds × 2 seams  ·  median across 48 seams per stage  ·  logarithmic scales",3)
for ax,key,label in zip(axs,["root_linear_dv","joint_dv","joint_accel_window_max"],
                        ["Root linear speed jump (m/s)","Joint speed jump RMS (rad/s)","Joint acceleration RMS (rad/s²)"]):
    x=[median(float(r[key]) for r in rows if r["stage"]==stage) for stage in ("M0","M1","M2")]
    marks=ax.bar(["Source","Unfused","Fused"],x,color=[gray,orange,teal])
    ax.set_yscale("log")
    ax.set_ylim(min(x)*.55,max(x)*1.9)
    ax.bar_label(marks,labels=[f"{a:.3g}" for a in x],padding=5)
    ax.set_ylabel(label)
    ax.xaxis.grid(False)
save(fig,"chart-boundary-fusion")

windows=json.loads((data/"raw/fusion-windows-144.json").read_text())
fig,axs=make("Choosing a fusion window involves trade-offs","24 saved generations per setting  ·  F5 resolves to 0.30 s for most clips",3)
labels=("0",".10",".20",".30",".40","Auto")
functions=[
    lambda entries: median(edge["joint"]["dv"] for x in entries for edge in x["edges"]),
    lambda entries: median(edge["joint"]["peak1"] for x in entries for edge in x["edges"]),
    lambda entries: median(x["common"] for x in entries if x["common"] is not None),
]
for ax,calc,y in zip(axs,functions,("Seam joint speed jump (rad/s)","Wide-window acceleration (rad/s²)","Fixed near-ground slip (m/s)")):
    values=[calc([x for x in windows if x["F"]==i]) for i in range(6)]
    ax.plot(range(5),values[:5],"o-",color=blue)
    ax.scatter(5,values[5],marker="D",color=orange,label="Adaptive window")
    ax.scatter(3,values[3],s=105,facecolor="none",edgecolor=teal,linewidth=2,label="Current .30 s")
    ax.set_xticks(range(6),labels)
    ax.set_xlabel("Window (s)")
    ax.set_ylabel(y)
    if ax is axs[0]: ax.legend(loc="upper right",fontsize=9,frameon=False)
save(fig,"chart-window-sweep")

rr=read_csv("seam-walk-hands-42.csv")
fig,axs=make("A saved seam shows the local velocity change","Walking turn → hands overhead  ·  seed 42  ·  left cut at 2.00 s",2)
for ax,key,label in zip(axs,["root_speed_m_s","joint_speed_rms_rad_s"],["Root linear speed (m/s)","Joint speed RMS (rad/s)"]):
    for mode,color,label2 in zip(("M0","M1","M2"),(gray,orange,teal),("Source","Unfused","Fused")):
        vv=[r for r in rr if r["stage"]==mode]
        ax.plot([float(x["time_from_seam_s"]) for x in vv],[float(x[key]) for x in vv],
                label=label2,color=color,lw=2.2)
    ax.axvline(0,ls="--",color="#526175",lw=1)
    ax.set(xlabel="Time relative to seam (s)",ylabel=label)
    ax.legend(frameon=False)
save(fig,"chart-seam-trace")

rr=read_csv("ending-turn-heading.csv")
fig,axs=make("A free end permits a different final heading","Walking turn  ·  same prompt, range and seed 42  ·  unwrapped heading relative to first edited frame")
ax=axs[0]
for mode,color,label in [("both",gray,"Preserve both"),("auto",teal,"Auto · free end")]:
    vv=[r for r in rr if r["mode"]==mode]
    ax.plot([float(x["time_s"]) for x in vv],np.rad2deg([float(x["relative_heading_rad"]) for x in vv]),color=color,label=label,lw=2.6)
ax.set(xlabel="Source time (s)",ylabel="Unwrapped heading change (deg)")
ax.axhline(-180,ls="--",color="#bec9d4",lw=1)
ax.legend(frameon=False)
save(fig,"chart-adaptive-turn")

obj=json.loads((data/"raw/chairs-geometry.json").read_text())
fig,axs=make("Migrating the seated tail reduces chair overlap",
             "Chair B · same start and target pose  ·  177 samples per trial  ·  geometry proxy",2)
methods=["Target anchor","Connector + tail"]
trial=[obj["geometry"][k]["B"] for k in ("end_anchor_B","connector_and_sit_B")]
bars(axs[0],methods,[x["max_frame_depth_m"]*100 for x in trial],[orange,teal],"{:.2f}")
bars(axs[1],methods,[x["frames_below_minus_2cm"] for x in trial],[orange,teal])
axs[0].set_ylabel("Maximum chair penetration (cm)")
axs[1].set_ylabel("Frames with penetration > 2 cm")
save(fig,"chart-chair-overlap")

rr=read_csv("nlp-training-curves.csv")
if rr:
    fig,axs=make("Training records for the T2 semantic corpus","Seeds 19, 37, 71  ·  vertical divider marks first fine-tuning epoch  ·  432 development instructions",2)
    for seed,color in zip(("19","37","71"),(teal,blue,orange)):
        trial=[x for x in rr if x["family"]=="T2" and x["seed"]==seed]
        loss=[(i,float(r["loss_joint"])) for i,r in enumerate(trial) if r.get("loss_joint")]
        if not loss: continue
        x,y=zip(*loss)
        axs[0].plot(x,y,color=color,marker=".",label="Seed "+seed)
        axs[1].plot(range(len(trial)),[int(r["correct"])/int(r["total"])*100 for r in trial],
                    color=color,marker=".",label="Seed "+seed)
        phase=next((i for i,r in enumerate(trial) if r["tuned_layers"]=="4"),None)
        if seed=="19" and phase is not None:
            for ax in axs: ax.axvline(phase,ls="--",color=gray)
    axs[0].set(xlabel="Recorded epoch checkpoint",ylabel="Weighted joint training loss")
    axs[1].set(xlabel="Recorded epoch checkpoint",ylabel="Development correct (%)")
    for ax in axs: ax.legend(frameon=False)
    save(fig,"chart-t2-training")
