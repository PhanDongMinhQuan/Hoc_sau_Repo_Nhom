"""Evaluate locked UCI HAR checkpoints on the official test subjects."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from har_data import CHANNELS, NAMES, read_original
from phase2 import HARModel, SIZES, now, write_csv, write_json

SEEDS = (38, 53, 91)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def macro_from_counts(cm):
    denom = cm.sum(-1) + cm.sum(-2)
    diag = cm.diagonal(axis1=-2, axis2=-1)
    return np.divide(2*diag, denom, out=np.zeros_like(diag, dtype=float), where=denom!=0).mean(-1)


def evaluate(root, out, phase2, manifest_path):
    started = now()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    manifest = json.loads(manifest_path.read_text())
    split_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    locked = read_rows(phase2/"main_checkpoints.csv")
    expected = {f"{variant}_{seed}" for variant in SIZES for seed in SEEDS}
    assert len(locked) == len(expected) and {r["run"] for r in locked} == expected
    for r in locked:
        digest = hashlib.sha256((phase2/r["checkpoint"]).read_bytes()).hexdigest()
        if digest != r["sha256"].lower():
            raise ValueError(f"Checkpoint differs from lock: {r['run']}")
    raw, y, people = read_original(root, "test")
    ids = np.unique(people)
    assert list(ids) == manifest["splits"]["test"]["subjects"] and len(y)==manifest["splits"]["test"]["after"]
    assert manifest["channels"] == CHANNELS
    mean = np.array(manifest["mean"], dtype=np.float32)[None,:,None]
    std = np.maximum(np.array(manifest["std"], dtype=np.float32), 1e-8)[None,:,None]
    x = torch.from_numpy((raw - mean) / std)
    order = np.random.default_rng(38).choice(len(y), 1000, replace=False)
    inputs = [x[i:i+1] for i in order]
    counts, predictions, times = {}, {}, {}
    runs, classes, subjects = [], [], []
    for r in locked:
        state = torch.load(phase2/r["checkpoint"], map_location="cpu", weights_only=True)
        cfg = state["config"]
        variant, seed = cfg["variant"], cfg["seed"]
        assert cfg["split_sha256"] == split_hash and r["run"] == f"{variant}_{seed}"
        model = HARModel(variant, cfg["dropout"]).eval()
        model.load_state_dict(state["model"])
        with torch.inference_mode():
            pred = torch.cat([model(b).argmax(1) for b in x.split(128)]).numpy()
            for b in inputs[:50]:
                model(b)
            elapsed = []
            for b in inputs:
                tick = time.perf_counter_ns()
                model(b)
                elapsed.append((time.perf_counter_ns()-tick)/1e6)
        times[(variant, seed)] = elapsed
        predictions[r["run"]] = pred
        class_f1 = f1_score(y, pred, average=None, labels=range(6), zero_division=0)
        runs.append(dict(variant=variant, seed=seed, epoch=state["epoch"], macro_f1=class_f1.mean(),
                         accuracy=accuracy_score(y,pred), balanced_accuracy=balanced_accuracy_score(y,pred),
                         median_ms=np.median(elapsed), p95_ms=np.percentile(elapsed,95)))
        classes.extend(dict(variant=variant,seed=seed,activity=n,f1=f) for n,f in zip(NAMES,class_f1))
        per_person = []
        for person in ids:
            mask = people == person
            cm = confusion_matrix(y[mask],pred[mask],labels=range(6))
            per_person.append(cm)
            subjects.append(dict(variant=variant,seed=seed,person=person,n=mask.sum(),
                                 errors=cm.sum()-cm.trace(),macro_f1=macro_from_counts(cm)))
        counts[(variant, seed)] = np.stack(per_person)
        np.testing.assert_allclose(macro_from_counts(sum(per_person)), class_f1.mean())
    write_csv(out/"test_runs.csv", runs)
    write_csv(out/"test_classes.csv", classes)
    write_csv(out/"test_subjects.csv", subjects)
    write_csv(out/"test_predictions.csv", [dict(line=i+1, person=people[i], actual_id=y[i]+1,
              **{name:int(p[i])+1 for name,p in predictions.items()}) for i in range(len(y))])
    weights = np.random.default_rng(38).multinomial(len(ids), [1/len(ids)]*len(ids), size=2000)
    boot, summary = {}, []
    train_runs = read_rows(phase2/"main_runs.csv")
    for variant in SIZES:
        matrices = np.stack([counts[variant,s] for s in SEEDS])
        boot[variant] = macro_from_counts(np.einsum("bp,spij->bsij",weights,matrices)).mean(1)
        group = [r for r in runs if r["variant"]==variant]
        scores = [r["macro_f1"] for r in group]
        all_times = np.concatenate([times[variant,s] for s in SEEDS])
        summary.append(dict(variant=variant, macro_f1=np.mean(scores), sd=np.std(scores,ddof=1),
                            accuracy=np.mean([r["accuracy"] for r in group]),
                            balanced_accuracy=np.mean([r["balanced_accuracy"] for r in group]),
                            params=SIZES[variant], median_ms=np.median(all_times), p95_ms=np.percentile(all_times,95),
                            mean_train_epoch_seconds_total=np.mean([float(r["epoch_seconds"]) for r in train_runs
                                                                   if r["variant"]==variant])))
    write_csv(out/"test_summary.csv", summary)
    comparisons = []
    for variant in ("M0","M1","A1","A2"):
        diffs = [macro_from_counts(counts["F",s].sum(0))-macro_from_counts(counts[variant,s].sum(0)) for s in SEEDS]
        lo, hi = np.percentile(boot["F"]-boot[variant],[2.5,97.5])
        comparisons.append(dict(comparison="F-"+variant,delta=np.mean(diffs),lower95=lo,upper95=hi,
                                **{f"seed_{s}":v for s,v in zip(SEEDS,diffs)},
                                practical=bool(np.mean(diffs)>=0.01 and min(diffs)>0)))
    write_csv(out/"paired_bootstrap.csv", comparisons)
    ref = predictions["F_38"]
    cm = confusion_matrix(y,ref,labels=range(6))
    fig, ax = plt.subplots(figsize=(8,6),layout="constrained")
    ConfusionMatrixDisplay(cm,display_labels=NAMES).plot(ax=ax,colorbar=False,cmap="Blues")
    ax.set_title("CNN-GRU · test · seed 38")
    fig.savefig(out/"test_confusion.png",dpi=160)
    plt.close(fig)
    np.fill_diagonal(cm,0)
    a,b = np.unravel_index(cm.argmax(),cm.shape)
    wrong = np.flatnonzero((y==a)&(ref==b))[0]
    right = np.flatnonzero((y==a)&(ref==a))[0]
    fig, axes = plt.subplots(2,1,figsize=(8,5),layout="constrained",sharex=True)
    for ax,i in zip(axes,(wrong,right)):
        ax.plot(np.arange(128)/50,raw[i,3:6].T)
        ax.set(title=f"Test #{i+1} · subject {people[i]} · {NAMES[y[i]]} → {NAMES[ref[i]]}",
               ylabel="Total acceleration (g)")
    axes[0].legend(["x","y","z"],ncol=3)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(out/"test_examples.png",dpi=160)
    plt.close(fig)
    write_json(out/"evaluation.json",dict(started=started,ended=now(),cpu=platform.processor(),
               torch=str(torch.__version__),threads=1,latency_batch=1,warmup=50,measurements_per_run=1000,
               bootstrap_draws=2000,bootstrap_seed=38,test_subjects=ids.tolist(),split_sha256=split_hash,
               example_error_line=int(wrong+1),example_correct_line=int(right+1),
               common_error=dict(actual=NAMES[a],predicted=NAMES[b],count=int(cm[a,b]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--phase2", type=Path, default=Path("experiments/phase2"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase1/split_manifest.json"))
    args = parser.parse_args()
    evaluate(args.data, args.out, args.phase2, args.manifest)
