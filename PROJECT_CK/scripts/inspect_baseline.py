"""Inspect the saved M0 on the fixed validation subjects."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score

from har_data import CHANNELS, NAMES, read_original
from phase1 import baseline


def write_rows(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def plot_training_log(run):
    with (run / "smoke_epochs.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in rows]
    fig, (loss, metric) = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for key, label in [("train_loss", "Huấn luyện"), ("val_loss", "Xác thực")]:
        loss.plot(epochs, [float(row[key]) for row in rows], marker="o", label=label)
    loss.set(ylabel="Cross-entropy", ylim=(0, None))
    loss.legend()
    scores = [float(row["val_macro_f1"]) for row in rows]
    metric.plot(epochs, scores, marker="o", color="#16715d")
    for epoch, score in zip(epochs, scores):
        metric.annotate(f"{score:.3f}", (epoch, score), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8)
    metric.set(ylabel="Macro-F1 xác thực", ylim=(0, 1.08))
    for ax in (loss, metric):
        ax.set(xlabel="Epoch", xticks=epochs)
    fig.suptitle("CNN-GAP · Lượt chạy thử")
    fig.savefig(run / "training_curves.png", dpi=180)
    plt.close(fig)


def inspect(root, run):
    manifest = json.loads((run / "split_manifest.json").read_text())
    if manifest["channels"] != CHANNELS:
        raise ValueError("Unexpected input channel order")
    raw, labels, subjects = read_original(root, "train")
    train = np.isin(subjects, manifest["splits"]["train"]["subjects"])
    valid = np.isin(subjects, manifest["splits"]["validation"]["subjects"])
    if np.any(train == valid) or sum(valid) != manifest["splits"]["validation"]["after"]:
        raise ValueError("Manifest requires row-level inspection")
    mean = np.array(manifest["mean"], dtype=np.float32)[None, :, None]
    std = np.maximum(np.array(manifest["std"], dtype=np.float32), 1e-8)[None, :, None]
    scaled = (raw - mean) / std
    percentiles = np.percentile(raw[train], [0, 1, 25, 50, 75, 99, 100], axis=(0, 2))
    write_rows(run / "training_channel_ranges.csv",
               ["channel", "unit", "min", "p01", "p25", "median", "p75", "p99", "max"],
               ([channel, "rad/s" if "gyro" in channel else "g", *values]
                for channel, values in zip(CHANNELS, percentiles.T)))
    np.testing.assert_allclose(scaled[train].mean(axis=(0,2), dtype=np.float64), 0, atol=1e-6)
    np.testing.assert_allclose(scaled[train].std(axis=(0,2), dtype=np.float64), 1, atol=1e-6)
    write_rows(run / "development_subject_counts.csv",
               ["subject", "split", *NAMES, "total"],
               ([person, "train" if train[subjects == person][0] else "validation",
                 *np.bincount(labels[subjects == person], minlength=6), sum(subjects == person)]
                for person in np.unique(subjects)))
    checkpoint = torch.load(run / "M0_smoke.pt", map_location="cpu")
    model = baseline(checkpoint["config"]["dropout"]).eval()
    model.load_state_dict(checkpoint["model"])
    torch.set_num_threads(4)
    with torch.inference_mode():
        predictions = np.concatenate([model(batch).argmax(1).numpy() for batch in
                                      torch.from_numpy(scaled[valid]).split(128)])
    expected, people = labels[valid], subjects[valid]
    cm = confusion_matrix(expected, predictions, labels=range(6))
    write_rows(run / "validation_confusion.csv", ["actual/predicted", *NAMES],
               ([name, *row] for name, row in zip(NAMES, cm)))
    write_rows(run / "validation_by_subject.csv", ["subject", "samples", "errors", "macro_f1"],
               ([p, sum(people == p), sum((people == p) & (predictions != expected)),
                 f1_score(expected[people == p], predictions[people == p], average="macro",
                          labels=range(6), zero_division=0)] for p in np.unique(people)))
    write_rows(run / "validation_errors.csv", ["original_train_line", "subject", "actual", "predicted"],
               ([line, person, NAMES[label], NAMES[pred]] for line, person, label, pred in
                zip(np.flatnonzero(valid)+1, people, expected, predictions) if pred != label))
    fig, ax = plt.subplots(figsize=(8,6), layout="constrained")
    ConfusionMatrixDisplay(cm, display_labels=NAMES).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("CNN-GAP · validation · seed 17")
    fig.savefig(run / "validation_confusion.png", dpi=160)
    plt.close(fig)
    plot_training_log(run)
    print(cm)
    print("Validation Macro-F1:", f1_score(expected, predictions, average="macro"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    inspect(args.data, args.run)
