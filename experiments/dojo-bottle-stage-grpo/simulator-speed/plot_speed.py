"""Plot critical-path budget and elapsed times from the public JSON report."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(data_path, output):
    data = json.loads(data_path.read_text())
    f = data["formal_train_critical_path_seconds_per_128"]
    rounds = data["formal_rounds_before_trial"]
    budget = [f["physics_step"]/60, f["reset_s"]/60, f["reward"]/60, f["render"]/60,
              mean(r["update_s"] for r in rounds)/60, mean(r["inference_s"] for r in rounds)/60]
    labels = ["Physics step", "Reset", "Task checks", "Training render", "Policy update", "Inference"]
    matplotlib.rcParams.update({"font.size":10, "svg.fonttype":"none", "svg.hashsalt":"dojo-public-performance"})
    fig, (ax, bx) = plt.subplots(1,2,figsize=(10.2,4.1), gridspec_kw={"width_ratios":[1.08,1.0]})
    fig.subplots_adjust(left=.15,right=.98,bottom=.16,top=.8,wspace=.54)
    for axis in (ax,bx):
        axis.spines[["right","top","left"]].set_visible(False)
        axis.spines["bottom"].set_color("#c7d1d9")
        axis.tick_params(axis="y",length=0,pad=7)
        axis.tick_params(axis="x",length=0,colors="#475463")
        axis.grid(axis="x",alpha=.2);axis.set_axisbelow(True)
        axis.set_xlabel("Wall time (min)")
    y = np.arange(len(budget))
    ax.barh(y,budget,color=["#226b70"]+["#9eb6b4"]*5,height=.62)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlim(0,21)
    for i,val in enumerate(budget):
        ax.text(val+.3,i,f"{val:.1f}",va="center",fontsize=9)
    ax.set_title("Selected costs per 128-episode training round",loc="left",fontsize=10.5,weight="bold",pad=14)
    cases = data["fixed_action_replay"]
    c = data["frozen_closed_loop"]
    timings = [[cases["g5-1"]["from_launch_to_result_s"]/60,cases["g6-2"]["from_launch_to_result_s"]/60],
               [c["arms"]["one_by_32"]["wall_from_start_s"]/60,c["arms"]["two_by_16"]["wall_from_start_s"]/60]]
    for ix,(name,color) in enumerate([("1 process × 32","#71828d"),("2 processes × 16","#127771")]):
        y=np.array([0,1]) + ix*.31
        vals=[row[ix] for row in timings]
        bx.barh(y,vals,label=name,color=color,height=.28)
        for pos,v in zip(y,vals): bx.text(v+.25,pos,f"{v:.1f}",va="center",fontsize=9)
    bx.set_yticks([.155,1.155],["Fixed actions\n400-step cap","Frozen policy\n700-step cap"])
    bx.set_ylim(1.85,-.55);bx.set_xlim(0,max(max(r) for r in timings)*1.22)
    bx.legend(loc="lower left",ncol=2,frameon=False,fontsize=8,handlelength=1)
    bx.set_title("Start to finish for 32 episodes",loc="left",fontsize=10.5,weight="bold",pad=14)
    fig.suptitle("Dojo bottle task: where time goes and what two processes save",fontsize=14,weight="bold",x=.04,ha="left")
    fig.savefig(output,metadata={"Date":None},bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"),dpi=120,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path);parser.add_argument("output",type=Path)
    args=parser.parse_args();main(args.data,args.output)
