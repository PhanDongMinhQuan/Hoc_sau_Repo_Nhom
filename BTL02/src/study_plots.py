"""Render the expanded study from logged metrics and native FER pixels."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from data import LABELS

INK="#173753"; TEAL="#087877"; ORANGE="#CE6837"; BLUE="#4777AA"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":INK,"text.color":INK})
def read(f):return json.loads(f.read_text(encoding="utf-8"))
def hist(folder,run):
    with (folder/"logs"/(run+".csv")).open() as f:return list(csv.DictReader(f))
def save(fig,folder,name):
    fig.savefig(folder/(name+".png"),dpi=150,bbox_inches="tight",pad_inches=.12,facecolor="white");plt.close(fig)
def axis_grid(axes):
    for a in np.ravel(axes):a.grid(axis="y",alpha=.18);a.set_axisbelow(True)

def filter_atlas(weights, destination):
    """Show all learned coefficients, with output channels on rows and inputs on columns."""
    outputs, inputs, height, width = weights.shape
    # One blank pixel separates adjacent kernels.
    tiles = np.full((outputs, height + 1, inputs, width + 1), np.nan)
    tiles[:, :height, :, :width] = weights.transpose(0, 2, 1, 3)
    image = tiles.reshape(outputs * (height + 1), inputs * (width + 1))
    limit = float(np.abs(weights).max())
    fig, ax = plt.subplots(figsize=(7.6, 10), layout="constrained")
    view = ax.imshow(image, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
    ax.set_xticks(np.arange(inputs)[::2] * (width + 1) + (width - 1) / 2, np.arange(inputs)[::2])
    ax.set_yticks(np.arange(outputs)[::2] * (height + 1) + (height - 1) / 2, np.arange(outputs)[::2])
    ax.set(xlabel="Kênh vào", ylabel="Kênh ra", title=f"{outputs} bộ lọc × {inputs} kênh vào")
    fig.colorbar(view, ax=ax, shrink=.65, label="Trọng số")
    save(fig, destination, "filters_full_tensor")

def gallery(figdir,x,y,ids,name):
    fig,axs=plt.subplots(4,8,figsize=(9.4,5.25),layout="constrained")
    for a,i in zip(axs.flat,ids):
        a.imshow(x[i],cmap="gray",vmin=0,vmax=255,interpolation="nearest");a.axis("off")
        a.set_title(f"{LABELS[y[i]]} · {i}",fontsize=8.5,pad=2)
    save(fig,figdir,name)
def data_plots(cache,root):
    ext=root/"extended";dst=ext/"figures";dst.mkdir(exist_ok=True)
    prof=read(ext/"results/data_profile.json")["splits"]
    with np.load(cache) as z:
        for key in ["train","valid"]:gallery(dst,z["x_"+key],z["y_"+key],prof[key]["gallery"],key+"_32")
        fig,axs=plt.subplots(1,2,figsize=(9,3.0),layout="constrained")
        for key,col in zip(["train","valid","test"],[TEAL,ORANGE,BLUE]):
            x=z["x_"+key]
            for a,measure,title,lim in [(axs[0],x.mean((1,2)),"Độ sáng trung bình",255),(axs[1],x.std((1,2)),"Độ lệch chuẩn pixel",130)]:
                a.hist(measure,bins=np.linspace(0,lim,27),density=True,histtype="step",lw=2,color=col,label=key)
                a.set_xlabel(title);a.set_ylabel("Mật độ")
        axs[0].legend(frameon=False);save(fig,dst,"brightness")
        fig,axs=plt.subplots(3,4,figsize=(7.4,4.8),layout="constrained")
        for row,i in enumerate(prof["train"]["gallery"][:3]):
            img=z["x_train"][i];pad=np.pad(img,3,mode="reflect")
            for j,(a,m) in enumerate(zip(axs[row],[img,img[:,::-1],pad[0:48,6:54],pad[6:54,0:48]])):
                a.imshow(m,cmap="gray",vmin=0,vmax=255);a.axis("off")
                if row==0:a.set_title(["Ảnh gốc","Lật ngang","Dịch (−3,+3)*","Dịch (+3,−3)*"][j],fontsize=9)
        save(fig,dst,"augment")
def all_plots(cache,root,scratch):
    ext=root/"extended";dst=ext/"figures";dst.mkdir(exist_ok=True)
    diag=read(ext/"results/diagnostics.json");selection=read(ext/"results/selection.json");score=read(ext/"results/test.json")
    runs=read(root/"results/runs.json")+read(ext/"results/runs.json")
    def curve(n):
        return hist(root if n[0] in "ABCD" else ext,n)
    def lines(ax,logs,key,label,color,style="-"):
        ax.plot([int(r["epoch"]) for r in logs],[float(r[key]) for r in logs],style,lw=2,label=label,color=color)
    for cfg in "EGHIJ":
        fig,axs=plt.subplots(1,2,figsize=(9.1,3.15),layout="constrained")
        for c,col in [("C",INK),(cfg,TEAL)]:
            logs=curve(c+"_38")
            lines(axs[0],logs,"valid_macro_f1",c,col)
            if cfg=="G":
                axs[1].plot([int(r["epoch"]) for r in logs],[100*(float(r["train_accuracy"])-float(r["valid_accuracy"])) for r in logs],label=c,color=col,lw=2)
            else:lines(axs[1],logs,"valid_loss",c,col)
        axs[0].set_ylabel("Macro-F1 · PublicTest");axs[1].set_ylabel("Train − val (điểm %)" if cfg=="G" else "Cross-entropy · PublicTest")
        for ax in axs:ax.legend(frameon=False);ax.set_xlabel("Epoch")
        axis_grid(axs);save(fig,dst,"control_"+cfg)
    fig,axs=plt.subplots(1,2,figsize=(9.1,3.15),layout="constrained")
    xx=np.arange(7)
    for k,c in enumerate("CF"):
        q=diag["validation"][c+"_38"]
        for a,m in zip(axs,["recall","f1"]):a.bar(xx+(k-.5)*.38,q[m],.37,color=[INK,TEAL][k],label=c)
    for a,label in zip(axs,["Recall","F1"]):
        a.set_ylabel(label+" · PublicTest");a.set_ylim(0,1);a.set_xticks(xx,LABELS,rotation=30,ha="right");a.legend(frameon=False)
    save(fig,dst,"weighting")
    fig,axs=plt.subplots(1,2,figsize=(9,3.3),layout="constrained")
    screen=sorted([r for r in runs if r["seed"]==38],key=lambda r:r["config"])
    for a,field,title in zip(axs,["val_f1","seconds"],["Macro-F1 tốt nhất · PublicTest","Thời gian chạy (giây)"]):
        a.bar([r["config"] for r in screen],[r[field] for r in screen],color=[ORANGE if r["config"]=="J" else TEAL for r in screen]);a.set_ylabel(title)
    axis_grid(axs);save(fig,dst,"cost")
    fig,ax=plt.subplots(figsize=(7.5,2.9),layout="constrained")
    for j,(c,mean) in enumerate(selection["mean_valid_f1"].items()):
        pair=sorted([r for r in runs if r["config"]==c],key=lambda r:r["seed"])
        ax.plot([0,1],[r["val_f1"] for r in pair],marker="o",lw=2.5,label=c)
    ax.set(xticks=[0,1],xticklabels=["Seed 38","Seed 53"],ylabel="Macro-F1 · PublicTest",xlim=(-.2,1.3));ax.legend(frameon=False);axis_grid([ax]);save(fig,dst,"seeds")
    logs=curve(selection["run"])
    fig,axs=plt.subplots(1,2,figsize=(9.1,3),layout="constrained")
    for ax,fields,title in zip(axs,[["train_loss","valid_loss"],["train_accuracy","valid_accuracy"]],["Cross-entropy","Accuracy"]):
        for field,co in zip(fields,[INK,TEAL]):lines(ax,logs,field,field.split("_")[0],co)
        chosen=next(r["epoch"] for r in runs if r["run"]==selection["run"])
        ax.axvline(chosen,color=ORANGE,ls=":",label="Epoch chọn");ax.legend(frameon=False,fontsize=8);ax.set(xlabel="Epoch",ylabel=title)
    axis_grid(axs);save(fig,dst,"learning")
    cm=np.array(score["confusion"]);fig,ax=plt.subplots(figsize=(7,4.65),layout="constrained")
    norm=cm/cm.sum(1,keepdims=True);im=ax.imshow(norm,vmin=0,vmax=1,cmap="Blues")
    for i,j in np.ndindex(cm.shape):ax.text(j,i,str(cm[i,j]),va="center",ha="center",color="white" if norm[i,j]>.55 else INK)
    ax.set(xticks=xx,yticks=xx,xticklabels=LABELS,yticklabels=LABELS,xlabel="Nhãn dự đoán",ylabel="Nhãn thật")
    fig.colorbar(im,ax=ax,label="Tỷ lệ trong hàng");save(fig,dst,"matrix")
    with np.load(cache) as z:
        x=z["x_test"]
        for mode in ["correct","wrong"]:
            fig,axs=plt.subplots(3,7,figsize=(9.3,4.55),layout="constrained")
            for k,samples in enumerate(diag["examples"][mode]):
                for j in range(3):
                    a=axs[j,k];a.axis("off")
                    if j==0:a.set_title(LABELS[k],fontsize=10)
                    if j>=len(samples):continue
                    rr=samples[j];a.imshow(x[rr["idx"]],cmap="gray",vmin=0,vmax=255,interpolation="nearest")
                    a.text(.5,-.03,f"#{rr['idx']} {LABELS[rr['pred']]}\n{rr['conf']:.0%}",transform=a.transAxes,ha="center",va="top",fontsize=7.5)
            save(fig,dst,"gallery_"+mode)
    bins=[v for v in diag["calibration"] if v["n"]]
    fig,axs=plt.subplots(1,2,figsize=(8.8,3.1),layout="constrained")
    axs[0].plot([0,1],[0,1],"--",color="#888");axs[0].plot([q["confidence"] for q in bins],[q["accuracy"] for q in bins],"o-",color=TEAL)
    axs[0].set(xlim=(0,1),ylim=(0,1),xlabel="Độ tin cậy trung bình",ylabel="Tỷ lệ đúng thực tế")
    axs[1].bar([q["low"]+.05 for q in bins],[q["n"] for q in bins],width=.085,color=TEAL);axs[1].set(xlim=(0,1),xlabel="Độ tin cậy",ylabel="Số ảnh")
    axis_grid(axs);save(fig,dst,"confidence")
    with np.load(scratch) as weights:
        filter_atlas(weights["filters"], dst)
        kernels=weights["filters"][:,0]
        rows=(len(kernels)+7)//8;fig,axs=plt.subplots(rows,8,figsize=(8.6,rows*.72),layout="constrained")
        bound=np.abs(kernels).max()
        for i,a in enumerate(axs.flat):
            a.axis("off")
            if i>=len(kernels):continue
            im=a.imshow(kernels[i],vmin=-bound,vmax=bound,cmap="RdBu_r",interpolation="nearest");a.set_title(str(i),fontsize=8,pad=1)
        fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.78,label="Trọng số");save(fig,dst,"filters_all")
        fig,axs=plt.subplots(3,6,figsize=(8.6,4.3),layout="constrained")
        for row in range(3):
            maps=weights["block"+str(row+1)]
            for k,a in enumerate(axs[row]):
                a.imshow(maps[k],cmap="magma",vmin=0,vmax=max(maps[:6].max(),1e-8));a.axis("off")
                a.set_title(f"B{row+1} · k{k}",fontsize=8,pad=1)
        save(fig,dst,"features")
        fig,axs=plt.subplots(1,4,figsize=(7.6,2.0),layout="constrained")
        axs[0].imshow(weights["sample"],cmap="gray",vmin=0,vmax=255);axs[0].set_title("Ảnh vào")
        for j in range(1,4):
            axs[j].imshow(weights["block"+str(j)].mean(0),cmap="magma");axs[j].set_title("TB khối "+str(j))
        for ax in axs:ax.axis("off")
        save(fig,dst,"feature_input")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cache",type=Path);p.add_argument("root",type=Path)
    p.add_argument("--scratch",type=Path);a=p.parse_args()
    data_plots(a.cache,a.root)
    if a.scratch:all_plots(a.cache,a.root,a.scratch)

