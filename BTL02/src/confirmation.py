"""Confirm F vs J across paired seeds, then refit on a duplicate-isolated FER2013 split."""
import argparse
import csv
import hashlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from extended import DESIGNS, read, load_model
from train import train_one, evaluate, write_json

OLD = (38, 53)
NEW = (71, 89, 107)
NAMES = ("F", "J")
SPLIT_SEED = 2202
GROUP_SEED = 38

def timestamp():
    return datetime.now(timezone.utc).isoformat()

def group_hash(image):
    """Give an image and its horizontal reflection the same digest."""
    direct=hashlib.sha256(image.tobytes()).hexdigest()
    reflected=hashlib.sha256(image[:, ::-1].tobytes()).hexdigest()
    return min(direct, reflected)

def make_folds(z):
    external={group_hash(img) for split in ("valid","test") for img in z["x_"+split]}
    x,y=z["x_train"],z["y_train"]
    groups=defaultdict(list)
    for i,img in enumerate(x):
        groups[group_hash(img)].append(i)
    reasons=defaultdict(int)
    cells=defaultdict(list)
    for key,indices in sorted(groups.items()):
        if key in external:
            reasons["in_official_evaluation"]+=len(indices)
        elif np.ptp(x[indices[0]])==0:
            reasons["constant"]+=len(indices)
        elif len(set(y[indices].tolist()))>1:
            reasons["ambiguous_label"]+=len(indices)
        else:
            idx=indices[0]
            cells[int(y[idx])].append((idx,key))
            reasons["redundant_copy"]+=len(indices)-1
    rows=[]
    rng=np.random.default_rng(SPLIT_SEED)
    for label in range(7):
        items=cells[label]
        order=rng.permutation(len(items))
        count=int(round(len(items)*.1))
        for k,j in enumerate(order):
            idx,key=items[j]
            fold="holdout" if k<count else ("validation" if k<2*count else "train")
            rows.append(dict(fold=fold,source_id=idx,label=label,group_hash=key))
    rows.sort(key=lambda r:r["source_id"])
    return rows,dict(reasons)

def write_rows(path, rows):
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run(cache, reference, out):
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    for folder in (out,out/"grouped"):
        for kind in ("logs","checkpoints","results"):
            (folder/kind).mkdir(parents=True,exist_ok=True)
    results=out/"results"
    groupdir=out/"grouped"
    gr=groupdir/"results"
    if (gr/"scores.json").exists():
        raise ValueError("Completed output already exists. Use a new output directory.")
    original=read(reference/"extended/results/runs.json")
    old=[r for r in original if r["config"] in NAMES and r["seed"] in OLD]
    with np.load(cache) as z:
        sha=str(z["source_sha256"])
        assert sha==read(reference/"results/protocol.json")["source_sha256"]
        plan=dict(source_sha256=sha,configs=list(NAMES),source_seeds=list(OLD),additional_seeds=list(NEW),
                  split_seed=SPLIT_SEED,group_model_seed=GROUP_SEED,threads=6,
                  choice="Highest unrounded mean of five paired PublicTest best macro-F1; ties go to F.",
                  official_test="Preserve the published J_38 result; no further PrivateTest model selection.",
                  sensitivity="Refit the five-seed winner and reference C from scratch; Training-only representatives. Drop groups overlapping official PublicTest/PrivateTest pixels including mirrors, constant and mixed-label groups, then deduplicate. Stratify by class (80/10/10); choose epoch on grouped validation only; score locked models on grouped holdout.")
        registration=results/"protocol.json"
        if registration.exists():
            saved=read(registration)
            if any(saved[k]!=v for k,v in plan.items()):
                raise ValueError("Protocol differs from the existing registration")
        else:
            write_json(registration,dict(**plan,registered_utc=timestamp()))
        x,y=z["x_train"],z["y_train"]
        tr=(torch.from_numpy(x),torch.from_numpy(y))
        va=(torch.from_numpy(z["x_valid"]),torch.from_numpy(z["y_valid"]))
        folds,reasons=make_folds(z)
        write_rows(gr/"folds.csv",folds)
        ids={fold:np.asarray([r["source_id"] for r in folds if r["fold"]==fold]) for fold in ("train","validation","holdout")}
        write_json(gr/"split_summary.json",dict(counts={k:np.bincount(y[v],minlength=7).tolist() for k,v in ids.items()},excluded_rows=reasons))
        def trial(folder,run_id,seed,train,valid):
            name=f"{run_id}_{seed}"
            log=folder/"results/runs.json"
            stored=read(log) if log.exists() else []
            for row in stored:
                if row["run"]==name:
                    if not (folder/"checkpoints"/(name+".pt")).is_file():
                        raise FileNotFoundError(name)
                    return row
            _,budget,options=DESIGNS[run_id] if run_id in NAMES else ("C",12,{})
            row=train_one(run_id,seed,train,valid,budget,folder,options)
            row["epochs"]=budget
            write_json(log,stored+[row])
            return row
        paired={}
        for seed in OLD+NEW:
            row={}
            for cfg in NAMES:
                record=(next(r for r in old if r["seed"]==seed and r["config"]==cfg)
                        if seed in OLD else trial(out,cfg,seed,tr,va))
                row[cfg]=record["val_f1"]
            paired[str(seed)]=dict(**row,delta_J_F=row["J"]-row["F"])
        stats={cfg:dict(mean=float(np.mean([v[cfg] for v in paired.values()])),
                        sd=float(np.std([v[cfg] for v in paired.values()],ddof=1))) for cfg in NAMES}
        winner=max(NAMES,key=lambda c:stats[c]["mean"])
        comparisons=np.array([row["delta_J_F"] for row in paired.values()])
        decision=dict(paired=paired,stats=stats,winner=winner,mean_delta=float(comparisons.mean()),
                      wins_J=int((comparisons>0).sum()),freeze_utc=timestamp())
        write_json(results/"decision.json",decision)
        def fold(key):
            return torch.from_numpy(x[ids[key]]),torch.from_numpy(y[ids[key]])
        train,valid=fold("train"),fold("validation")
        selected=[trial(groupdir,cfg,GROUP_SEED,train,valid) for cfg in ("C",winner)]
        write_json(gr/"locked.json",dict(runs=[r["run"] for r in selected],epochs=[r["epoch"] for r in selected],utc=timestamp()))
        test=fold("holdout")
        scores={}
        predictions=[dict(source_id=int(i),label=int(y[i])) for i in ids["holdout"]]
        for r in selected:
            model=load_model(groupdir/"checkpoints"/(r["run"]+".pt"))
            scores[r["config"]],pred,prob=evaluate(model,*test)
            for p,c,v in zip(predictions,pred,prob):
                p[r["config"]+"_prediction"]=int(c)
                p[r["config"]+"_confidence"]=float(v)
        write_rows(gr/"predictions.csv",predictions)
        write_json(gr/"scores.json",dict(winner=winner,models=scores,evaluated_utc=timestamp()))
        print("Five-seed winner",winner,stats,"grouped",scores[winner]["accuracy"],scores[winner]["macro_f1"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.cache,a.reference,a.out)

