"""Matched validation experiments on FER2013. Freeze the extended selection before its test evaluation."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from model import build_model
from train import evaluate, train_one, write_json

DESIGNS = {
    "E": ("SGD + momentum", 12, {"optimizer":"sgd"}),
    "F": ("cross-entropy có trọng số", 12, {"weighted":True}),
    "G": ("Dropout = 0", 12, {"dropout":0.0}),
    "H": ("Translation ±3 px", 12, {"translate":True}),
    "I": ("Residual CNN", 12, {"residual":True}),
    "J": ("Cosine 30 epochs", 30, {}),
}
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
def load_model(path):
    cp=torch.load(path,map_location="cpu",weights_only=True)
    cfg=cp.get("options",{})
    net=build_model(cp["depth"],cfg).to(memory_format=torch.channels_last)
    net.load_state_dict(cp["state"])
    return net.eval()
def fit(cache, reference, out):
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    for name in ["logs","checkpoints","results"]:
        (out/name).mkdir(parents=True,exist_ok=True)
    if (out/"results/test.json").exists():
        raise ValueError("Choose a fresh output folder.")
    base_runs=read(reference/"results/runs.json")
    base=[r for r in base_runs if r["config"]=="C"]
    with np.load(cache) as z:
        def split(name):
            return torch.from_numpy(z["x_"+name]),torch.from_numpy(z["y_"+name])
        assert str(z["source_sha256"])==read(reference/"results/protocol.json")["source_sha256"]
        tr,va=split("train"),split("valid")
        plan=out/"results/protocol.json"
        if not plan.exists():
            write_json(plan,dict(designs=DESIGNS,registered_utc=datetime.now(timezone.utc).isoformat(),
                      control="C", primary_metric="PublicTest macro-F1",seeds=[38,53],
                      decision="Screen E-J at seed 38; confirm the best two at 53; compare their two-seed means with C. Use seed 38 checkpoint of the winner. Original test results were already available."))
        elif read(plan)["designs"]!={k:list(v) for k,v in DESIGNS.items()}:
            raise ValueError("Existing run has a different design")
        results=out/"results/runs.json"
        runs=read(results) if results.exists() else []
        def experiment(name,seed):
            if any(r["run"]==f"{name}_{seed}" for r in runs):
                return
            title,epochs,opts=DESIGNS[name]
            row=train_one(name,seed,tr,va,epochs,out,opts)
            row.update(design=title,epochs=epochs)
            runs.append(row)
            write_json(results,runs)
        for name in DESIGNS:
            experiment(name,38)
        screened=[r for r in runs if r["seed"]==38]
        top=[r["config"] for r in sorted(screened,key=lambda r:-r["val_f1"])[:2]]
        for name in top:
            experiment(name,53)
        means={c:float(np.mean([r["val_f1"] for r in base+runs if r["config"]==c])) for c in ["C"]+top}
        winner=max(means,key=means.get)
        base_dir=reference if winner=="C" else out
        selected=dict(finalists=top,mean_valid_f1=means,config=winner,run=winner+"_38",
                      frozen_utc=datetime.now(timezone.utc).isoformat())
        write_json(out/"results/selection.json",selected)
        model=load_model(base_dir/"checkpoints"/(selected["run"]+".pt"))
        te=split("test")
        score,pred,conf=evaluate(model,*te)
        score.update(run=selected["run"],evaluated_utc=datetime.now(timezone.utc).isoformat())
        write_json(out/"results/test.json",score)
        with (out/"results/test_predictions.csv").open("w",newline="") as f:
            writer=csv.writer(f);writer.writerow(["private_index","label","prediction","confidence"])
            writer.writerows(zip(range(len(pred)),te[1].tolist(),pred.tolist(),conf.tolist()))
        print(selected,score["accuracy"],score["macro_f1"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    fit(a.cache,a.reference,a.out)

