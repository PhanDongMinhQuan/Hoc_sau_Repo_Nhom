"""Rebuild the scientific figures from the CSVs, selected checkpoint and FER cache."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import subprocess
import sys
import tempfile
from data import LABELS

NAVY, TEAL, BLUE, ORANGE = "#173753", "#087E80", "#3971B2", "#C46B36"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.labelcolor":NAVY, "text.color":NAVY})

def build(root, cache):
    dst = root / "figures"
    dst.mkdir(exist_ok=True)
    def read(name):
        return json.loads((root/"results"/(name+".json")).read_text(encoding="utf-8"))
    def save(fig,name):
        fig.savefig(dst/(name+".png"),dpi=175,facecolor="white",bbox_inches="tight",pad_inches=0.12)
        plt.close(fig)
    protocol, chosen, test = read("protocol"),read("selection"),read("test")
    run = chosen["run"]
    fig,ax=plt.subplots(figsize=(8,2.45),layout="constrained")
    bars=ax.bar(LABELS,protocol["train_counts"],color=[ORANGE if i==1 else TEAL for i in range(7)])
    ax.bar_label(bars,padding=2,fontsize=9)
    ax.set(ylim=(0,8300),ylabel="Ảnh huấn luyện")
    save(fig,"01_distribution")
    fig,axes=plt.subplots(1,2,figsize=(8.7,2.9),layout="constrained")
    for name,color in zip("ABCD",[NAVY,ORANGE,BLUE,TEAL]):
        with (root/"logs"/f"{name}_38.csv").open() as file:
            rows=list(csv.DictReader(file))
        ep=[int(r["epoch"]) for r in rows]
        for ax,key in zip(axes,["valid_macro_f1","valid_loss"]):
            vals=[float(r[key]) for r in rows]
            ax.plot(ep,vals,label=name,color=color,lw=2)
            ax.set_xlabel("Epoch")
            ax.grid(axis="y",alpha=.18)
    axes[0].set_ylabel("Macro-F1 · PublicTest")
    axes[1].set_ylabel("Cross-entropy · PublicTest")
    axes[0].legend(ncol=4,frameon=False,fontsize=9,loc="lower right")
    save(fig,"02_validation")
    cm=np.array(test["confusion"])
    fig,ax=plt.subplots(figsize=(6.0,4.15),layout="constrained")
    im=ax.imshow(cm/cm.sum(axis=1,keepdims=True),vmin=0,vmax=1,cmap="Blues")
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]/cm[i].sum()>.55 else NAVY)
    ax.set(xticks=range(7),yticks=range(7),xticklabels=LABELS,yticklabels=LABELS,
           xlabel="Nhãn dự đoán",ylabel="Nhãn thật")
    plt.setp(ax.get_xticklabels(),rotation=24,ha="right")
    fig.colorbar(im,ax=ax,label="Tỷ lệ theo hàng",shrink=.78)
    save(fig,"03_confusion")
    with (root/"results"/"test_predictions.csv").open() as file:
        rows=list(csv.DictReader(file))
    y=np.array([int(r["label"]) for r in rows])
    pred=np.array([int(r["prediction"]) for r in rows])
    conf=np.array([float(r["confidence"]) for r in rows])
    off=cm.copy()
    np.fill_diagonal(off,0)
    true,wrong=map(int,np.unravel_index(np.argmax(off),off.shape))
    wrong_ids=np.where((y==true)&(pred==wrong))[0]
    correct_ids=np.where((y==true)&(pred==true))[0]
    def first_three(ids):
        return ids[:3].tolist()
    ids=first_three(correct_ids)+first_three(wrong_ids)
    with np.load(cache) as data:
        x=data["x_test"]
    fig,axs=plt.subplots(2,3,figsize=(6.3,3.7),layout="constrained")
    for ax,i in zip(axs.flat,ids):
        ax.imshow(x[i],vmin=0,vmax=255,cmap="gray",interpolation="nearest")
        ax.axis("off")
        ax.set_title(f"#{i}   {LABELS[pred[i]]}  {conf[i]:.0%}",size=10)
    save(fig,"04_cases")
    # Isolate PyTorch and the plotting backend, which may load different OpenMP DLLs on Windows.
    with tempfile.TemporaryDirectory() as temp:
        target=Path(temp)/"weights.npy"
        subprocess.run([sys.executable,str(Path(__file__).with_name("filters.py")),
                        str(root/"checkpoints"/(run+".pt")),str(target)],check=True)
        weights=np.load(target)
    kernels=weights[:24,0]
    limit=np.abs(kernels).max()
    fig,axs=plt.subplots(3,8,figsize=(7,2.6),layout="constrained")
    for i,(ax,k) in enumerate(zip(axs.flat,kernels)):
        ax.imshow(k,vmin=-limit,vmax=limit,cmap="RdBu_r",interpolation="nearest")
        ax.axis("off")
        ax.set_title(str(i),fontsize=8,pad=1)
    fig.colorbar(axs.flat[0].images[0],ax=axs.ravel().tolist(),shrink=.83,label="Trọng số")
    save(fig,"05_filters")
    notes=dict(true=true,wrong=wrong,count=int(cm[true,wrong]),case_ids=ids,
               support=int(cm[true].sum()),kernel_shape=list(weights.shape),scale=float(limit))
    (root/"results"/"figure_details.json").write_text(json.dumps(notes,indent=2),encoding="utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("cache",type=Path)
    args=parser.parse_args()
    build(args.root,args.cache)

