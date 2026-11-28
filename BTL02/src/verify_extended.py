"""Independently recompute extended selection, confusion, ECE and paired accuracy from logs."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from extended import DESIGNS, load_model, read
from train import metrics,evaluate
from verify import check

def verify(root,cache):
    check(root,cache)
    ext=root/"extended"
    result=ext/"results"
    runs=read(result/"runs.json");baseline=read(root/"results/runs.json")
    chosen=read(result/"selection.json");test=read(result/"test.json")
    diagnostic=read(result/"diagnostics.json")
    assert len(runs)==8 and len({r["run"] for r in runs})==8
    for r in runs:
        with (ext/"logs"/(r["run"]+".csv")).open() as f:log=list(csv.DictReader(f))
        assert len(log)==r["epochs"]==DESIGNS[r["config"]][1]
        assert [int(v["epoch"]) for v in log]==list(range(1,len(log)+1))
        best=max(log,key=lambda row:float(row["valid_macro_f1"]))
        assert int(best["epoch"])==r["epoch"]
        np.testing.assert_allclose([r["val_acc"],r["val_f1"]],[float(best["valid_accuracy"]),float(best["valid_macro_f1"])])
        np.testing.assert_allclose(diagnostic["validation"][r["run"]]["macro_f1"],r["val_f1"])
    screen=sorted([r for r in runs if r["seed"]==38],key=lambda r:-r["val_f1"])
    assert set(r["config"] for r in screen)==set(DESIGNS)
    top=[r["config"] for r in screen[:2]]
    assert chosen["finalists"]==top
    assert sorted(r["config"] for r in runs if r["seed"]==53)==sorted(top)
    mean={c:np.mean([r["val_f1"] for r in runs+baseline if r["config"]==c]) for c in ["C"]+top}
    for c in mean:np.testing.assert_allclose(mean[c],chosen["mean_valid_f1"][c])
    assert chosen["config"]==max(mean,key=mean.get)
    assert chosen["run"]==test["run"]==chosen["config"]+"_38"
    assert chosen["frozen_utc"]<=test["evaluated_utc"]
    def rows(f):
        with f.open() as h:return list(csv.DictReader(h))
    preds=rows(result/"test_predictions.csv");old=rows(root/"results/test_predictions.csv")
    y=np.array([int(r["label"]) for r in preds]);p=np.array([int(r["prediction"]) for r in preds])
    conf=np.array([float(r["confidence"]) for r in preds])
    assert [int(r["private_index"]) for r in preds]==list(range(3589))
    for k,v in metrics(y,p).items():np.testing.assert_allclose(v,test[k])
    oldp=np.array([int(r["prediction"]) for r in old]);hit=p==y
    counts=[int((hit&(oldp==y)).sum()),int((hit&(oldp!=y)).sum()),int((~hit&(oldp==y)).sum()),int((~hit&(oldp!=y)).sum())]
    assert counts==[diagnostic["paired"][k] for k in ("both_correct","only_final","only_control","both_wrong")]
    total=0.
    for row in diagnostic["calibration"]:
        selected=(conf>=row["low"]) & ((conf<row["high"]) if row["high"]<1 else conf<=1)
        assert selected.sum()==row["n"]
        if row["n"]:
            total+=row["n"]*abs(conf[selected].mean()-hit[selected].mean())
    np.testing.assert_allclose(total/len(y),diagnostic["ece"],atol=1e-7)
    if cache:
        torch.set_num_threads(6)
        folder=root if chosen["config"]=="C" else ext
        model=load_model(folder/"checkpoints"/(chosen["run"]+".pt"))
        with np.load(cache) as z:
            np.testing.assert_array_equal(z["y_test"],y)
            _,again,scores=evaluate(model,torch.from_numpy(z["x_test"]),torch.from_numpy(y))
        np.testing.assert_array_equal(again,p);np.testing.assert_allclose(scores,conf,atol=1e-6)
    print(f"PASS extended: {len(runs)} new runs, {sum(r['epochs'] for r in runs)} new epochs, {test['correct']}/3589 from {chosen['run']}.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--cache",type=Path)
    a=p.parse_args();verify(a.root,a.cache)

