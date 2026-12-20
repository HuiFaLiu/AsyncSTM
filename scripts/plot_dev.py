"""Plot observed train diagnostics and the frozen development curves when available."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR",str(Path(".venv/mpl").resolve()))
os.environ.setdefault("MPLBACKEND","Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np

from async_stm.sim.schedule import read_csv
from async_stm.sim.store import read

ROOT = Path("outputs/dec20")
OUT = Path("docs/figures")
DARK, TEAL, ORANGE, BLUE, LIGHT = "#183247","#087D74","#C45227","#3064A1","#DEE7ED"
font = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
font_manager.fontManager.addfont(font.get_file())
plt.rcParams.update({"font.family":font.get_name(), "axes.unicode_minus":False,
                     "text.color":DARK, "axes.labelcolor":DARK, "xtick.color":DARK,
                     "ytick.color":DARK, "axes.edgecolor":LIGHT, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.spines.left":False, "font.size":11,
                     "xtick.major.size":0, "ytick.major.size":0})


def diagnostics():
    fig = plt.figure(figsize=(12,7.8))
    gs = fig.add_gridspec(2,2,hspace=.58, wspace=.26,top=.83,bottom=.115,left=.091,right=.954)
    a, b, c = fig.add_subplot(gs[0,0]), fig.add_subplot(gs[0,1]), fig.add_subplot(gs[1,:])
    fig.text(.058,.937,"ALFWorld   /   30 道训练题的开发诊断",fontsize=20,weight="bold")
    fig.text(.059,.889,"Qwen2.5-7B-Instruct   ·   seed 0   ·   每类 5 题   ·   两组都从冻结底座交互，更新只在隔离副本上测量",color="#4C6274")
    table = read_csv(ROOT/"pilot_by_task.csv")
    x = np.arange(len(table))
    a.set_title("同题成功数",loc="left",weight="bold",pad=12)
    for offset,key,color,name in [(-.18,"pilot",BLUE,"首组  6/30"),(.18,"constrained",TEAL,"约束版  15/30")]:
        a.bar(x+offset,[int(r[key]) for r in table],width=.33,color=color,label=name)
    a.set_xticks(x,[r["task"] for r in table])
    a.set_yticks(range(6))
    a.set_ylim(0,6.5)
    a.grid(axis="y",color=LIGHT)
    a.set_axisbelow(True)
    a.legend(frameon=False,ncol=2,loc="upper right",fontsize=10)
    b.set_title("约束版的源题动作损失",loc="left",weight="bold",pad=12)
    for p in sorted(Path("outputs/dec19/constrained/probes").glob("*.json")):
        r = read(p)
        vals = [r["loss"][0],r["ce_full"],r["ce_decoded"]]
        b.plot(range(3),vals,color=TEAL if vals[-1]<vals[0] else ORANGE,
               marker="o",markersize=4,lw=1.3,alpha=.8)
    b.set_yscale("log")
    b.set_xticks([0,1,2],["更新前","两步 SGD 后","压缩解码后"])
    b.set_xlim(-.12,2.2)
    b.grid(axis="y",color=LIGHT)
    b.text(1.0,1.06,"13 条下降  /  2 条上升",ha="right",transform=b.transAxes,fontsize=10)
    c.set_title("固定参考时间轴上的完成机会",loc="left",weight="bold",pad=13)
    plan = read_csv(ROOT/"clock/schedule.csv")
    m = read(ROOT/"clock/manifest.json")
    for cut in m["cut_ms"]:
        c.axvline(cut/1000,color="#A9BCC9",ls="--",lw=1,zorder=0)
    for row in plan:
        start,end = (int(row[k])/1000 for k in ("start_ms","finish_ms"))
        a_id = int(row["agent"])
        c.barh(6-a_id,end-start,left=start,color=[BLUE,BLUE,TEAL,TEAL,ORANGE][a_id-1],
               height=.55,edgecolor="white",lw=1.2)
    for i,end in enumerate(m["actual_ref_end_ms"]):
        c.text(end/1000+.65,5-i,f"{end/1000:.1f} s",va="center",fontsize=10)
    c.set_xlim(0,m["budget_ms"]/1000+7)
    c.set_yticks(range(5,0,-1),["A1  快","A2  快","A3  中","A4  中","A5  慢"])
    c.set_xticks([0]+[cut/1000 for cut in m["cut_ms"]], [f"{p}%" for p in range(0,101,20)])
    fig.text(.059,.032,"每段代表一题。虚拟预算为 89.748 秒，中、慢档成本假设为快档的 2 倍和 4 倍。源题损失使用对数轴。",color="#4C6274",fontsize=10.5)
    fig.savefig(OUT/"dec20_diagnostics.png",dpi=145)
    plt.close(fig)


def seen_plot(specs):
    fig, axes = plt.subplots(1,2,figsize=(11.8,4.9))
    fig.subplots_adjust(left=.078,right=.965,wspace=.17,top=.75,bottom=.2)
    fig.text(.06,.89,"冻结快照在 12 道 valid_seen 开发题上的表现",fontsize=18,weight="bold")
    fig.text(.06,.823,"每类 2 题，共同时间预算 89.748 虚拟秒。各点重复使用同一批题。",fontsize=11)
    for a,clock in zip(axes,("F","D")):
        a.set_title("F   固定机会" if clock=="F" else "D   动态时长",loc="left",weight="bold")
        for name,color,line,marker,size in [("frozen",DARK,"-","o",10),("add",TEAL,"--","s",7),
                                             ("stale",ORANGE,":","D",4)]:
            spec = clock+"-"+name
            if spec not in specs:
                raise ValueError("need both complete trios")
            data = read_csv(ROOT/"seen"/(spec+"_curve.csv"))
            assert [r["percent"] for r in data]==["0","20","40","60","80","100","end"]
            x = [int(r["cut_ms"])/89748 for r in data[:6]]
            y = [int(r["wins"])/12 for r in data[:6]]
            a.plot(x,y,label=name.title(),color=color,lw=2,ls=line,marker=marker,
                   ms=size,mfc="white" if size>4 else color,mew=1.5)
        a.xaxis.set_major_formatter(PercentFormatter(1))
        a.set_xticks(np.arange(6)/5)
        a.set_ylim(-.04,1.04)
        a.set_yticks(np.arange(7)/6,[f"{i}/12" for i in range(0,13,2)])
        a.grid(axis="y",color=LIGHT)
    axes[0].legend(frameon=False,ncol=3,loc="lower left",bbox_to_anchor=(-.05,-.32))
    fig.text(.952,.057,"仅开发诊断  ·  单种子  ·  无 valid_unseen 结果",ha="right",color="#4C6274")
    fig.savefig(OUT/"dec20_seen.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seen", action="store_true")
    args = p.parse_args()
    if args.seen:
        seen_plot([f"{c}-{m}" for c in "FD" for m in ("frozen","add","stale")])
    else:
        diagnostics()
