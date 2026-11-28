"""Audit selection, raw fold identifiers, epoch logs and checkpoint predictions."""
import argparse
import csv
from pathlib import Path
from statistics import median
import numpy as np
import torch
from confirmation import OLD, NEW, make_folds, group_hash
from confirmation_summary import calculate
from extended import read, load_model, DESIGNS
from train import evaluate,metrics
from verify_extended import verify as verify_original

def csv_rows(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def verify_medium(root, cache):
    folder = root / "medium"
    protocol = read(folder / "results/protocol.json")
    comparison = read(folder / "results/comparison.json")
    rows = csv_rows(folder / "results/public_predictions.csv")
    assert set(comparison) == {"C_38", "M_38"}
    assert (protocol["seed"], protocol["epochs"], protocol["batch"]) == (38, 12, 256)
    assert [int(r["public_index"]) for r in rows] == list(range(3589))
    expected = np.array([int(r["label"]) for r in rows])
    if cache:
        with np.load(cache) as data:
            assert str(data["source_sha256"]) == protocol["source_sha256"]
            np.testing.assert_array_equal(expected, data["y_valid"])
            valid = torch.from_numpy(data["x_valid"]), torch.from_numpy(data["y_valid"])
    reference_log = csv_rows(root / "logs/C_38.csv")
    for name, directory in (("C_38", root), ("M_38", folder)):
        summary = comparison[name]
        log = csv_rows(directory / "logs" / (name + ".csv"))
        assert [int(e["epoch"]) for e in log] == list(range(1, 13))
        assert [e["lr"] for e in log] == [e["lr"] for e in reference_log]
        if name == "M_38":
            assert protocol["started_utc"] <= log[0]["utc_end"]
        best = max(log, key=lambda e: float(e["valid_macro_f1"]))
        assert int(best["epoch"]) == summary["epoch"]
        np.testing.assert_allclose([float(best["valid_accuracy"]), float(best["valid_macro_f1"]),
                                    median(float(e["seconds"]) for e in log)],
                                   [summary["accuracy"], summary["macro_f1"], summary["median_seconds"]])
        preds = np.array([int(r[name]) for r in rows])
        scores = metrics(expected, preds)
        for key in ("correct", "n", "accuracy", "macro_f1", "confusion"):
            np.testing.assert_allclose(scores[key], summary[key])
        net = load_model(directory / "checkpoints" / (name + ".pt"))
        assert sum(p.numel() for p in net.parameters()) == summary["parameters"]
        if name == "M_38":
            convs = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
            assert [m.out_channels for m in convs] == [16, 16, 32, 32, 32, 64, 64, 64]
            assert all(m.kernel_size == (3, 3) and m.stride == (1, 1) for m in convs)
            assert sum(isinstance(m, torch.nn.MaxPool2d) for m in net.modules()) == 3
            assert summary["parameters"] == 2485463
        if cache:
            _, replay, _ = evaluate(net, *valid)
            np.testing.assert_array_equal(replay, preds)
    print("PASS: MEDIUM quarter and C_38, 12 matched epochs, 3,589 PublicTest predictions each.")

def verify(root,cache=None):
    verify_original(root,cache)
    folder=root/"confirmation";group=folder/"grouped"
    original=read(root/"extended/results/runs.json")
    official=read(folder/"results/runs.json");group_runs=read(group/"results/runs.json")
    decision=read(folder/"results/decision.json");winner=decision["winner"]
    locked=read(group/"results/locked.json");final=read(group/"results/scores.json")
    registration=read(folder/"results/protocol.json")
    assert registration["registered_utc"]<decision["freeze_utc"]<=locked["utc"]<=final["evaluated_utc"]
    assert {(r["config"],r["seed"]) for r in official}=={(c,k) for k in NEW for c in ("F","J")} and len(official)==6
    assert [(r["config"],r["seed"]) for r in group_runs]==[("C",38),(winner,38)]
    assert locked["runs"]==[r["run"] for r in group_runs] and locked["epochs"]==[r["epoch"] for r in group_runs]
    for base,runs in [(folder,official),(group,group_runs)]:
        for run in runs:
            log=csv_rows(base/"logs"/(run["run"]+".csv"))
            started_after = registration["registered_utc"] if base == folder else decision["freeze_utc"]
            ended_before = decision["freeze_utc"] if base == folder else locked["utc"]
            times = [row["utc_end"] for row in log]
            assert times == sorted(times) and started_after <= times[0] <= times[-1] <= ended_before
            assert len(log)==run["epochs"]==(DESIGNS[run["config"]][1] if run["config"]!="C" else 12)
            assert [int(l["epoch"]) for l in log]==list(range(1,len(log)+1))
            best=max(log,key=lambda r:float(r["valid_macro_f1"]))
            assert int(best["epoch"])==run["epoch"]
            np.testing.assert_allclose([float(best["valid_macro_f1"]),float(best["valid_accuracy"])],[run["val_f1"],run["val_acc"]])
    for name in ("F","J"):
        values=[]
        for seed in OLD+NEW:
            row=next(r for r in original+official if r["run"]==f"{name}_{seed}")
            values.append(row["val_f1"])
            np.testing.assert_allclose(row["val_f1"],decision["paired"][str(seed)][name])
        np.testing.assert_allclose([np.mean(values),np.std(values,ddof=1)],[decision["stats"][name]["mean"],decision["stats"][name]["sd"]])
    assert winner==max(("F","J"),key=lambda c:decision["stats"][c]["mean"])==final["winner"]
    for pair in decision["paired"].values():
        np.testing.assert_allclose(pair["delta_J_F"],pair["J"]-pair["F"])
    folds=csv_rows(group/"results/folds.csv")
    assert len({r["source_id"] for r in folds})==len({r["group_hash"] for r in folds})==len(folds)
    split=read(group/"results/split_summary.json")
    assert sum(split["excluded_rows"].values())+len(folds)==28709
    indices={k:np.array([int(r["source_id"]) for r in folds if r["fold"]==k]) for k in ("train","validation","holdout")}
    for k in indices:
        labels=[int(r["label"]) for r in folds if r["fold"]==k]
        np.testing.assert_array_equal(np.bincount(labels,minlength=7),split["counts"][k])
    rows=csv_rows(group/"results/predictions.csv")
    np.testing.assert_array_equal([int(r["source_id"]) for r in rows],indices["holdout"])
    labels=np.array([int(r["label"]) for r in rows])
    np.testing.assert_array_equal(labels, [int(r["label"]) for r in folds if r["fold"]=="holdout"])
    for c in ("C",winner):
        pred=np.array([int(r[c+"_prediction"]) for r in rows])
        for k,v in metrics(labels,pred).items():
            np.testing.assert_allclose(v,final["models"][c][k])
    actual=calculate(folder);logged=read(folder/"results/analysis.json")
    for key,value in actual.items():
        if isinstance(value,dict):
            assert value==logged[key]
        else:
            np.testing.assert_allclose(value,logged[key])
    if cache:
        with np.load(cache) as z:
            assert str(z["source_sha256"])==registration["source_sha256"]
            expected,excluded=make_folds(z)
            assert excluded==split["excluded_rows"]
            for observed,r in zip(folds,expected,strict=True):
                assert observed=={k:str(v) for k,v in r.items()}
            forbidden={group_hash(img) for k in ("valid","test") for img in z["x_"+k]}
            assert forbidden.isdisjoint(r["group_hash"] for r in folds)
            np.testing.assert_array_equal(z["y_train"][indices["holdout"]],labels)
            xtr,ytr=z["x_train"],z["y_train"]
            official_valid=torch.from_numpy(z["x_valid"]),torch.from_numpy(z["y_valid"])
            def replay(folder,run,test,check_test):
                net=load_model(folder/"checkpoints"/(run["run"]+".pt"))
                m,p,confidence=evaluate(net,*test)
                if check_test:
                    c=run["config"]
                    np.testing.assert_array_equal(p,[int(r[c+"_prediction"]) for r in rows])
                    np.testing.assert_allclose(confidence,[float(r[c+"_confidence"]) for r in rows],atol=1e-6)
                else:
                    np.testing.assert_allclose(m["macro_f1"],run["val_f1"])
            for r in official:replay(folder,r,official_valid,False)
            for r in group_runs:
                for k in ("validation","holdout"):
                    idx=indices[k]
                    replay(group,r,(torch.from_numpy(xtr[idx]),torch.from_numpy(ytr[idx])),k=="holdout")
    print(f"PASS: 5 paired seeds, {len(folds)} unique groups, {len(rows)} holdout predictions per model, winner {winner}.")
    if (root / "medium").is_dir():
        verify_medium(root, cache)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--cache",type=Path)
    a=p.parse_args();verify(a.root,a.cache)

