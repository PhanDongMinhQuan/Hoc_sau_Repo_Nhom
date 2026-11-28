"""Compare the MEDIUM_CNN architecture from demo_code.html to C_38 on PublicTest."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np
import torch

from extended import load_model, read
from train import BATCH, evaluate, train_one, write_json


def epoch_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def run(cache, root):
    folder = root / "medium"
    result = folder / "results"
    for name in ("results", "checkpoints", "logs"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    if (result / "comparison.json").exists():
        raise FileExistsError("Completed MEDIUM comparison here. Use a new rerun root.")
    reference = read(root / "results/protocol.json")
    baseline = next(r for r in read(root / "results/runs.json") if r["run"] == "C_38")
    assert reference["epochs"] == 12 and reference["batch"] == BATCH == 256
    torch.set_num_threads(reference["threads"])
    torch.use_deterministic_algorithms(True)
    with np.load(cache, allow_pickle=False) as data:
        assert str(data["source_sha256"]) == reference["source_sha256"]
        def split(key):
            return (torch.from_numpy(data["x_" + key]), torch.from_numpy(data["y_" + key]))
        train, valid = split("train"), split("valid")
        assert (len(train[0]), len(valid[0])) == (28709, 3589)
        plan = dict(source="demo_code.html, MEDIUM_CNN", source_sha256=reference["source_sha256"],
                    comparator="C_38", candidate="M_38", conv_widths=[16, 32, 64],
                    convolutions_per_block=[2, 3, 3], dense_width=1024,
                    seed=38, epochs=12, batch=BATCH, threads=torch.get_num_threads(),
                    pytorch=str(torch.__version__), train_split="Training", evaluation_split="PublicTest",
                    selection="Earliest epoch maximizing PublicTest macro-F1, evaluate both metrics there",
                    timing="Median of 12 train-plus-validation epoch durations, seconds",
                    started_utc=datetime.now(timezone.utc).isoformat())
        write_json(result / "protocol.json", plan)
        record = train_one("M", 38, train, valid, 12, folder, {"architecture":"medium_quarter"})
        record["epochs"] = 12
        write_json(result / "runs.json", [record])
        outcome = {}
        predictions = []
        for row, directory in ((baseline, root), (record, folder)):
            name = row["run"]
            log = epoch_rows(directory / "logs" / (name + ".csv"))
            model = load_model(directory / "checkpoints" / (name + ".pt"))
            score, predicted, _ = evaluate(model, *valid)
            np.testing.assert_allclose([score["accuracy"], score["macro_f1"]], [row["val_acc"], row["val_f1"]])
            outcome[name] = dict(epoch=row["epoch"], parameters=sum(p.numel() for p in model.parameters()),
                                 median_seconds=median(float(e["seconds"]) for e in log),
                                 seconds=row["seconds"], accuracy=score["accuracy"], macro_f1=score["macro_f1"],
                                 correct=score["correct"], n=score["n"], confusion=score["confusion"])
            predictions.append(predicted)
        with (result / "public_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["public_index", "label", "C_38", "M_38"])
            for i, values in enumerate(zip(valid[1].tolist(), *predictions, strict=True)):
                writer.writerow((i, *values))
        write_json(result / "comparison.json", outcome)
        for name, stats in outcome.items():
            print(name, stats["epoch"], stats["median_seconds"], stats["accuracy"], stats["macro_f1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run(args.cache, args.root)
