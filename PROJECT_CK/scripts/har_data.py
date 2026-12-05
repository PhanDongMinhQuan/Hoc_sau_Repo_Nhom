import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

CHANNELS = [f"{sensor}_{axis}" for sensor in ("body_acc", "total_acc", "body_gyro") for axis in "xyz"]
NAMES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Laying"]


def read_original(root, split):
    folder = root / split
    subjects = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)
    labels = np.loadtxt(folder / f"y_{split}.txt", dtype=int) - 1
    signals = np.stack([
        np.loadtxt(folder / "Inertial Signals" / f"{channel}_{split}.txt", dtype=np.float32)
        for channel in CHANNELS
    ], axis=1)
    if signals.shape != (len(labels), 9, 128) or subjects.shape != labels.shape:
        raise ValueError(f"{split}: signal rows, labels or subjects are misaligned")
    if not np.isfinite(signals).all():
        raise ValueError(f"{split}: non-finite signal value")
    if set(labels) != set(range(6)):
        raise ValueError(f"{split}: expected all six activity labels")
    return signals, labels, subjects


def overlap_counts(parts):
    # Count exact boundary matches at the dataset's original 64-sample stride.
    signatures = {}
    for split, (signals, _, _) in parts.items():
        halves = []
        for span in (slice(0, 64), slice(64, 128)):
            halves.append(Counter(hashlib.sha256(row[:, span].tobytes()).digest()
                                  for row in signals))
        signatures[split] = halves
    return {
        f"{left}_suffix_to_{right}_prefix": sum(
            n * signatures[right][0][key] for key, n in signatures[left][1].items()
        )
        for left in parts for right in parts if left != right
    }


def prepare(root, output):
    output.mkdir(parents=True, exist_ok=True)
    x, y, ids = read_original(root, "train")
    xt, yt, it = read_original(root, "test")
    train, val = next(GroupShuffleSplit(n_splits=1, test_size=5, random_state=38).split(x, y, ids))
    assert len(set(ids[train])) == 16 and len(set(ids[val])) == 5 and len(set(it)) == 9
    assert set(ids).isdisjoint(it) and set(ids[train]).isdisjoint(ids[val])
    parts = {"test": (xt, yt, it), "validation": (x[val], y[val], ids[val]),
             "train": (x[train], y[train], ids[train])}
    previous, manifest = {}, {"seed": 38, "channels": CHANNELS, "splits": {}}
    manifest["cross_split_exact_64_step_overlaps"] = overlap_counts(parts)
    counts = []
    for name, (signals, labels, people) in parts.items():
        hashes = [hashlib.sha256(row.tobytes()).digest() for row in signals]
        keep = np.array([key not in previous for key in hashes])
        for key, label in zip(hashes, labels):
            if previous.setdefault(key, int(label)) != label:
                raise ValueError("Conflicting labels on identical input")
        parts[name] = signals[keep], labels[keep], people[keep]
        summary = Counter(labels[keep])
        assert len(summary) == 6
        manifest["splits"][name] = dict(subjects=sorted(map(int, set(people[keep]))),
            before=len(labels), after=int(keep.sum()), duplicates_within=len(hashes)-len(set(hashes)),
            class_counts={NAMES[i]: int(summary[i]) for i in range(6)})
        counts.extend((name, i+1, NAMES[i], summary[i]) for i in range(6))
    train_x, train_y, _ = parts["train"]
    mean = train_x.mean(axis=(0, 2), dtype=np.float64)
    std = train_x.std(axis=(0, 2), dtype=np.float64)
    manifest.update(mean=mean.tolist(), std=std.tolist())
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    with (output / "class_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "class_id", "activity", "samples"])
        writer.writerows(counts)
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True, constrained_layout=True)
    for i, ax in enumerate(axes.flat):
        row = train_x[np.flatnonzero(train_y == i)[0]]
        ax.plot(np.arange(128)/50, row[:3].T, linewidth=1)
        ax.set(title=NAMES[i], ylabel="Body acceleration (g)", xlabel="Time (s)")
    axes.flat[0].legend(["x", "y", "z"], ncol=3, fontsize=8)
    fig.savefig(output / "train_examples.png", dpi=160)
    plt.close(fig)
    datasets = {}
    for name in ("train", "validation"):
        signals, labels, _ = parts[name]
        datasets[name] = ((signals - mean.astype("float32")[None,:,None]) /
                          np.maximum(std, 1e-8).astype("float32")[None,:,None], labels)
    return datasets
