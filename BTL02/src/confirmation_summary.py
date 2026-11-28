"""Summarize paired seeds and paired holdout predictions; generate the two research figures."""
import argparse
import csv
from pathlib import Path
import json
from math import comb
import numpy as np

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def counts_metrics(y, pred):
    matrix=np.bincount(7*y+pred,minlength=49).reshape(7,7)
    f1=2*np.diag(matrix)/np.maximum(matrix.sum(0)+matrix.sum(1),1)
    return np.diag(matrix).sum()/len(y), f1.mean()

def calculate(folder):
    decision=load(folder/"results/decision.json")
    scores=load(folder/"grouped/results/scores.json")
    winner=decision["winner"]
    seed_values=np.asarray([v["delta_J_F"] for v in decision["paired"].values()])
    novel=seed_values[2:]
    nonzero=seed_values[seed_values!=0]
    tail=min(int((nonzero>0).sum()),int((nonzero<0).sum()))
    exact=min(1.,2*sum(comb(len(nonzero),i) for i in range(tail+1))/(2**len(nonzero)))
    with (folder/"grouped/results/predictions.csv").open() as h:
        rows=list(csv.DictReader(h))
    y=np.array([int(row["label"]) for row in rows])
    control=np.array([int(row["C_prediction"]) for row in rows])
    challenger=np.array([int(row[winner+"_prediction"]) for row in rows])
    point=np.array(counts_metrics(y,challenger))-np.array(counts_metrics(y,control))
    rng=np.random.default_rng(2203)
    bootstrap=[]
    for _ in range(2000):
        idx=rng.integers(len(y),size=len(y))
        bootstrap.append(np.array(counts_metrics(y[idx],challenger[idx]))-
                         np.array(counts_metrics(y[idx],control[idx])))
    intervals=np.percentile(bootstrap,[2.5,97.5],axis=0).T
    hit=challenger==y
    return dict(new_seed_mean_delta=float(novel.mean()),new_seed_wins_J=int((novel>0).sum()),
                paired_delta_sd=float(seed_values.std(ddof=1)),two_sided_sign_p=exact,
                grouped_delta=point.tolist(),grouped_delta_ci=intervals.tolist(),
                grouped_paired=dict(both_correct=int((hit&(control==y)).sum()),
                       only_winner=int((hit&(control!=y)).sum()),only_C=int((~hit&(control==y)).sum()),
                       both_wrong=int((~hit&(control!=y)).sum())),bootstrap_repeats=2000,bootstrap_seed=2203)

def chart(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
    dest=folder/"figures"
    dest.mkdir(exist_ok=True)
    decision=load(folder/"results/decision.json")
    pairs=decision["paired"]
    seeds=list(pairs)
    fig,ax=plt.subplots(figsize=(8.8,3.5),layout="constrained")
    for j,seed in enumerate(seeds):
        f,jscore=[100*pairs[seed][c] for c in ["F","J"]]
        ax.plot([f,jscore],[j,j],color="#99afb5",lw=2)
        ax.scatter(f,j,color="#365879",s=65,label="F · CE theo lớp" if j==0 else None,zorder=3,marker="s")
        ax.scatter(jscore,j,color="#d26535",s=70,label="J · lịch 30 epoch" if j==0 else None,zorder=3)
    ax.set(yticks=range(len(seeds)),yticklabels=["Seed "+k for k in seeds],xlabel="Macro-F1 trên PublicTest (%)")
    ax.invert_yaxis();ax.grid(axis="x",alpha=.2);ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.19),ncol=2)
    fig.savefig(dest/"paired_seeds.png",dpi=175,bbox_inches="tight");plt.close(fig)
    scores=load(folder/"grouped/results/scores.json")
    fig,ax=plt.subplots(figsize=(9.0,3.1),layout="constrained")
    names=["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]
    pos=np.arange(7)
    for off,c,col in [(-.19,"C","#365879"),(.19,scores["winner"],"#008481")]:
        ax.bar(pos+off,100*np.array(scores["models"][c]["f1"]),.36,label=c,color=col)
    ax.set(xticks=pos,xticklabels=names,ylabel="F1 trên holdout nội bộ (%)",ylim=(0,100))
    ax.legend(frameon=False,ncol=2);ax.grid(axis="y",alpha=.15)
    fig.savefig(dest/"grouped_class_f1.png",dpi=175,bbox_inches="tight");plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);a=p.parse_args()
    out=calculate(a.folder)
    (a.folder/"results/analysis.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    chart(a.folder)

