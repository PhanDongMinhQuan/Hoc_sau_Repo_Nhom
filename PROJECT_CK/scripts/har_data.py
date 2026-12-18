"""Đọc tín hiệu gốc, chia theo người và chuẩn hóa bằng thống kê của tập train."""

import csv
import hashlib
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

CHANNELS = [f"{sensor}_{axis}" for sensor in ("body_acc", "total_acc", "body_gyro") for axis in "xyz"]
NAMES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Laying"]


def read_ids(folder, split):
    """Đọc mã người và nhãn UCI, chuyển nhãn 1–6 sang chỉ số lớp 0–5."""
    subjects = np.loadtxt(folder / f"subject_{split}.txt", ndmin=1)
    labels = np.loadtxt(folder / f"y_{split}.txt", ndmin=1)
    if labels.ndim != 1 or subjects.shape != labels.shape:
        raise ValueError(f"{split}: số dòng mã người và nhãn không khớp")
    if not np.isin(subjects, np.arange(1, 31)).all():
        raise ValueError(f"{split}: mã người phải là số nguyên từ 1 đến 30")
    if set(labels) != set(range(1, 7)):
        raise ValueError(f"{split}: cần đủ sáu nhãn UCI từ 1 đến 6")
    return labels.astype(int) - 1, subjects.astype(int)


def read_original(root, split):
    folder = root / split
    labels, subjects = read_ids(folder, split)
    signals = np.stack(
        [
            np.loadtxt(folder / "Inertial Signals" / f"{channel}_{split}.txt", dtype=np.float32)
            for channel in CHANNELS
        ],
        axis=1,
    )
    if signals.shape != (len(labels), 9, 128):
        raise ValueError(f"{split}: mỗi nhãn cần một cửa sổ 9 kênh × 128 thời điểm")
    if not np.isfinite(signals).all():
        raise ValueError(f"{split}: tín hiệu có giá trị không hữu hạn")
    return signals, labels, subjects


def split_digest(manifest):
    """Tính mã băm trên nội dung JSON để đọc được cùng checkpoint trên Windows và Linux."""
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def standardize(signals, manifest):
    """Chuẩn hóa một cửa sổ hoặc một lô có hai chiều cuối là kênh và thời gian."""
    if manifest["channels"] != CHANNELS or signals.shape[-2:] != (len(CHANNELS), 128):
        raise ValueError("Kiểm tra thứ tự chín kênh và 128 thời điểm trong cửa sổ")
    mean = np.asarray(manifest["mean"], dtype=np.float32)
    std = np.asarray(manifest["std"], dtype=np.float32)
    if mean.shape != (9,) or std.shape != (9,) or not np.isfinite([mean, std]).all() or (std < 0).any():
        raise ValueError("Thống kê chuẩn hóa cần đủ mean và std hợp lệ cho chín kênh")
    with np.errstate(over="ignore", invalid="ignore"):
        result = (signals.astype(np.float32, copy=False) - mean[:, None]) / np.maximum(std[:, None], 1e-8)
    if not np.isfinite(result).all():
        raise ValueError("Biên độ tín hiệu vượt phạm vi tính toán. Hãy kiểm tra đơn vị và dữ liệu CSV.")
    return result


def development_masks(people, manifest):
    """Đối chiếu danh sách người trước khi lấy các dòng train và validation."""
    splits = manifest["splits"]
    masks = {name: np.isin(people, splits[name]["subjects"]) for name in ("train", "validation")}
    if (masks["train"] == masks["validation"]).any() or np.isin(people, splits["test"]["subjects"]).any():
        raise ValueError("Có người thuộc nhiều tập hoặc chưa được phân vào tập nào")
    for name, mask in masks.items():
        split = splits[name]
        if np.unique(people[mask]).tolist() != split["subjects"] or mask.sum() != split["before"]:
            raise ValueError(f"{name}: mã người hoặc số dòng khác manifest")
        # Số dòng UCI bắt đầu từ 1. Bản gốc không có cửa sổ trùng giữa các tập.
        for line in split.get("excluded_lines", []):
            if not 1 <= line <= len(people) or not mask[line - 1]:
                raise ValueError(f"{name}: số dòng bị loại không hợp lệ")
            mask[line - 1] = False
        if mask.sum() != split["after"]:
            raise ValueError(f"{name}: số dòng sau khi xử lý trùng khác manifest")
    return masks


def check_test_subjects(people, manifest):
    test = manifest["splits"]["test"]
    if np.unique(people).tolist() != test["subjects"] or len(people) != test["after"]:
        raise ValueError("Số dòng hoặc mã người kiểm tra khác manifest")
    for name in ("train", "validation"):
        if np.isin(people, manifest["splits"][name]["subjects"]).any():
            raise ValueError(f"Người kiểm tra xuất hiện trong tập {name}")


def overlap_counts(parts):
    # Với độ chồng lấp 50%, nửa cuối cửa sổ này có thể là nửa đầu cửa sổ kế tiếp.
    signatures = {}
    for split, (signals, _, _) in parts.items():
        halves = []
        for span in (slice(0, 64), slice(64, 128)):
            halves.append(Counter(hashlib.sha256(row[:, span].tobytes()).digest() for row in signals))
        signatures[split] = halves
    return {
        f"{left}_suffix_to_{right}_prefix": sum(
            n * signatures[right][0][key] for key, n in signatures[left][1].items()
        )
        for left in parts
        for right in parts
        if left != right
    }


def prepare(root, output):
    output.mkdir(parents=True, exist_ok=True)
    x, y, ids = read_original(root, "train")
    xt, yt, it = read_original(root, "test")
    train, val = next(GroupShuffleSplit(n_splits=1, test_size=5, random_state=38).split(x, y, ids))
    if (len(set(ids[train])), len(set(ids[val])), len(set(it))) != (16, 5, 9):
        raise ValueError("Cách chia phải có 16 người train, 5 người xác thực và 9 người test")
    if not set(ids).isdisjoint(it) or not set(ids[train]).isdisjoint(ids[val]):
        raise ValueError("Có người xuất hiện trong nhiều tập")
    # Ưu tiên giữ cửa sổ ở test, sau đó đến validation và cuối cùng là train.
    parts = {
        "test": (xt, yt, it),
        "validation": (x[val], y[val], ids[val]),
        "train": (x[train], y[train], ids[train]),
    }
    previous, manifest = {}, {"seed": 38, "channels": CHANNELS, "splits": {}}
    manifest["cross_split_exact_64_step_overlaps"] = overlap_counts(parts)
    counts = []
    for name, (signals, labels, people) in parts.items():
        hashes = [hashlib.sha256(row.tobytes()).digest() for row in signals]
        keep = np.array([key not in previous for key in hashes])
        for key, label in zip(hashes, labels):
            if previous.setdefault(key, int(label)) != label:
                raise ValueError("Hai cửa sổ tín hiệu giống nhau có nhãn khác nhau")
        parts[name] = signals[keep], labels[keep], people[keep]
        summary = Counter(labels[keep])
        if len(summary) != 6:
            raise ValueError(f"{name}: thiếu lớp sau khi loại cửa sổ trùng")
        manifest["splits"][name] = dict(
            subjects=sorted(map(int, set(people))),
            before=len(labels),
            after=int(keep.sum()),
            duplicates_within=len(hashes) - len(set(hashes)),
            class_counts={NAMES[i]: int(summary[i]) for i in range(6)},
        )
        if not keep.all():
            indices = train if name == "train" else val
            manifest["splits"][name]["excluded_lines"] = (indices[~keep] + 1).tolist()
        counts.extend((name, i + 1, NAMES[i], summary[i]) for i in range(6))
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
        ax.plot(np.arange(128) / 50, row[:3].T, linewidth=1)
        ax.set(title=NAMES[i], ylabel="Body acceleration (g)", xlabel="Time (s)")
    axes.flat[0].legend(["x", "y", "z"], ncol=3, fontsize=8)
    fig.savefig(output / "train_examples.png", dpi=160)
    plt.close(fig)
    datasets = {}
    for name in ("train", "validation"):
        signals, labels, _ = parts[name]
        datasets[name] = standardize(signals, manifest), labels
    return datasets
