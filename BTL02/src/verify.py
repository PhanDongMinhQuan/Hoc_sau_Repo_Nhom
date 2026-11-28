"""Cross-check metrics against saved predictions and optionally rerun the chosen weights."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from model import EmotionCNN
from train import metrics, evaluate

def check(root,cache=None):
    def load(name):
        return json.loads((root/"results"/(name+".json")).read_text(encoding="utf-8"))
    def same(a,b):
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
    proto, runs, selection, test = map(load,["protocol","runs","selection","test"])
    for r in runs:
        with (root/"logs"/(r["run"]+".csv")).open() as stream:
            epochs=list(csv.DictReader(stream))
        assert len(epochs)==proto["epochs"]
        best=max(epochs,key=lambda x:float(x["valid_macro_f1"]))
        assert int(best["epoch"])==r["epoch"]
        same(float(best["valid_macro_f1"]),r["val_f1"])
        same(float(best["valid_accuracy"]),r["val_acc"])
    first=[r for r in runs if r["seed"]==proto["seeds"][0]]
    assert len(first)==4 and {r["config"] for r in first}==set("ABCD")
    finalists=[r["config"] for r in sorted(first,key=lambda r:-r["val_f1"])[:2]]
    assert finalists==selection["finalists"] and len(runs)==6
    means={c:np.mean([r["val_f1"] for r in runs if r["config"]==c]) for c in finalists}
    for c,v in means.items():
        same(v,selection["mean_valid_f1"][c])
    winner=max(finalists,key=means.get)
    assert selection["run"]==test["run"]==f"{winner}_{proto['seeds'][0]}"
    assert selection["frozen_utc"]<=test["evaluated_utc"]
    with (root/"results"/"test_predictions.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    assert [int(r["private_index"]) for r in rows]==list(range(3589))
    y=np.array([int(r["label"]) for r in rows])
    pred=np.array([int(r["prediction"]) for r in rows])
    for k,v in metrics(y,pred).items():
        same(v,test[k])
    if cache:
        torch.set_num_threads(proto["threads"])
        torch.use_deterministic_algorithms(True)
        with np.load(cache) as data:
            assert str(data["source_sha256"])==proto["source_sha256"]
            np.testing.assert_array_equal(data["y_test"],y)
            for k in ("train","valid"):
                np.testing.assert_array_equal(np.bincount(data["y_"+k]),proto[k+"_counts"])
            cp=torch.load(root/"checkpoints"/(test["run"]+".pt"),map_location="cpu",weights_only=True)
            model=EmotionCNN(cp["depth"]).to(memory_format=torch.channels_last)
            model.load_state_dict(cp["state"])
            summary,replay,confidence=evaluate(model,torch.from_numpy(data["x_test"]),torch.from_numpy(y))
            np.testing.assert_array_equal(replay,pred)
            np.testing.assert_allclose(confidence,[float(r["confidence"]) for r in rows],atol=1e-6)
            same(summary["accuracy"],test["accuracy"])
    print(f"PASS: {len(runs)} runs, {sum(1 for r in runs)*proto['epochs']} epochs, {len(rows)} predictions, {test['correct']} correct; {selection['run']}")
    
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache",type=Path)
    a=parser.parse_args()
    check(a.root,a.cache)

