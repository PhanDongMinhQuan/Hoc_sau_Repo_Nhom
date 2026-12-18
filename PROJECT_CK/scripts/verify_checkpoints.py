"""Kiểm tra mô hình độc lập, trọng số, dự đoán từng dòng và Macro-F1.

Chạy từ PROJECT_CK. Phạm vi mặc định gồm 15 lượt chính, 25 lượt CPU và 5 lượt A3.
Dùng --scope main nếu chỉ cần kiểm chứng bộ 15 checkpoint của đề cương.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

CHANNELS = [f"{s}_{a}" for s in ("body_acc", "total_acc", "body_gyro") for a in "xyz"]
VARIANTS = ("M0", "M1", "F", "A1", "A2")
SEEDS = ("38", "53", "91")
EXPECTED_PARAMS = {"M0": 12358, "M1": 37190, "F": 37318, "A1": 37318, "A2": 37318, "A3": 37318}
MASKED = {"A1": slice(6, 9), "A2": slice(3, 6), "A3": slice(0, 3)}


class ProposalNet(nn.Module):
    """Kiến trúc theo mục 4.1 của đề cương."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.encoder = nn.Sequential(
            nn.Conv1d(9, 32, 5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.3),
        )
        self.head = nn.Linear(64, 6)
        if variant == "M1":
            self.temporal = nn.Sequential(nn.Conv1d(64, 192, 1), nn.ReLU(), nn.Conv1d(192, 64, 1), nn.ReLU())
        elif variant != "M0":
            self.temporal = nn.GRU(64, 64, batch_first=True)

    def forward(self, x):
        if self.variant in MASKED:
            x = x.clone()
            x[:, MASKED[self.variant]] = 0
        features = self.encoder(x)
        if self.variant == "M0":
            pooled = features.mean(-1)
        elif self.variant == "M1":
            pooled = self.temporal(features).mean(-1)
        else:
            pooled = self.temporal(features.transpose(1, 2))[1][-1]
        return self.head(pooled)


def load_split(root, split):
    folder = root / split
    x = np.stack(
        [np.loadtxt(folder / "Inertial Signals" / f"{c}_{split}.txt", dtype=np.float32) for c in CHANNELS],
        axis=1,
    )
    y = np.loadtxt(folder / f"y_{split}.txt", dtype=int) - 1
    subjects = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)
    if x.shape != (len(y), 9, 128) or subjects.shape != y.shape or not np.isfinite(x).all():
        raise ValueError(f"{split}: tín hiệu không hữu hạn hoặc số dòng không khớp")
    if set(np.unique(y)) != set(range(6)):
        raise ValueError(f"{split}: nhãn UCI không hợp lệ")
    return x, y, subjects


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


CPU_SEEDS = SEEDS + ("64", "77")
EXPERIMENTS = {
    "main": ("phase2", "phase3", VARIANTS, SEEDS),
    "cpu": ("bo_sung_cpu", "bo_sung_cpu/test", VARIANTS, CPU_SEEDS),
    "a3": ("ablation_a3", "ablation_a3/test", ("A3",), CPU_SEEDS),
}


def check_log(run_dir, state):
    """Kiểm tra epoch tốt nhất theo log, giữ epoch đầu nếu có nhiều điểm bằng nhau."""
    config = json.loads((run_dir / "config.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    history = read_csv(run_dir / "epochs.csv")
    epochs = [int(row["epoch"]) for row in history]
    if not epochs or epochs != list(range(1, result["epochs"] + 1)):
        raise ValueError(f"{run_dir.name}: log thiếu hoặc trùng epoch")
    scores = np.array([float(row["val_macro_f1"]) for row in history])
    if not np.isfinite(scores).all():
        raise ValueError(f"{run_dir.name}: điểm xác thực không hữu hạn")
    best = int(scores.argmax())
    if (
        state["config"] != config
        or state["epoch"] != epochs[best]
        or result["best_epoch"] != epochs[best]
        or scores[best] != result["val_macro_f1"]
    ):
        raise ValueError(f"{run_dir.name}: cấu hình hoặc epoch trong checkpoint khác log")


def check_experiment(folder, name, x, y, people, split_hash):
    model_dir, test_dir, variants, seeds = EXPERIMENTS[name]
    expected = {f"{variant}_{seed}" for variant in variants for seed in seeds}
    locks = read_csv(folder / model_dir / "main_checkpoints.csv")
    scores = read_csv(folder / test_dir / "test_runs.csv")
    predictions = read_csv(folder / test_dir / "test_predictions.csv")
    reported = {f"{r['variant']}_{r['seed']}": r for r in scores}
    if (
        len(locks) != len(expected)
        or len(scores) != len(expected)
        or set(reported) != expected
        or {r["run"] for r in locks} != expected
    ):
        raise ValueError(f"{name}: thiếu, trùng hoặc thừa lượt chạy")
    if not predictions or set(predictions[0]) != expected | {"line", "actual_id", "person"}:
        raise ValueError(f"{name}: các cột dự đoán khác danh sách checkpoint")
    identity = [(int(r["line"]), int(r["actual_id"]), int(r["person"])) for r in predictions]
    if identity != list(zip(range(1, len(y) + 1), y + 1, people)):
        raise ValueError(f"{name}: thứ tự dòng, nhãn hoặc người của tập kiểm tra bị thay đổi")
    rows = []
    for lock in locks:
        run = lock["run"]
        variant, seed = run.split("_")
        path = folder / model_dir / "main" / run / "best.pt"
        if lock["checkpoint"].replace("\\", "/") != f"main/{run}/best.pt":
            raise ValueError(f"{name}/{run}: sai đường dẫn trong bảng khóa")
        sha = hashlib.sha256(path.read_bytes()).hexdigest().upper()
        if sha != lock["sha256"].upper() or path.stat().st_size != int(lock["bytes"]):
            raise ValueError(f"{name}/{run}: SHA-256 khác bảng khóa")
        state = torch.load(path, map_location="cpu", weights_only=True)
        check_log(path.parent, state)
        cfg = state["config"]
        score = reported[run]
        if (
            cfg["variant"] != variant
            or str(cfg["seed"]) != seed
            or cfg["split_sha256"] != split_hash
            or state["epoch"] != int(score["epoch"])
        ):
            raise ValueError(f"{name}/{run}: sai mô hình, seed, cách chia hoặc epoch")
        model = ProposalNet(variant).eval()
        model.load_state_dict(state["model"], strict=True)
        with torch.inference_mode():
            pred = torch.cat([model(b).argmax(1) for b in x.split(128)]).numpy()
        f1 = f1_score(y, pred, labels=range(6), average="macro", zero_division=0)
        if not np.isfinite(float(score["macro_f1"])):
            raise ValueError(f"{name}/{run}: Macro-F1 trong bảng không hữu hạn")
        if not np.isclose(np.mean(pred == y), float(score["accuracy"]), atol=1e-10, rtol=0):
            raise ValueError(f"{name}/{run}: Accuracy tính lại khác bảng kết quả")
        saved = np.array([int(r[run]) - 1 for r in predictions])
        rows.append(
            dict(
                dot=name,
                run=run,
                sha256_khop=True,
                so_tham_so=sum(p.numel() for p in model.parameters()),
                so_tham_so_de_cuong=EXPECTED_PARAMS[variant],
                epoch_chon=state["epoch"],
                so_du_doan=len(pred),
                sai_khac=int(np.count_nonzero(pred != saved)),
                macro_f1_tinh_lai=f1,
                macro_f1_bao_cao=float(score["macro_f1"]),
                chenh_lech=abs(f1 - float(score["macro_f1"])),
            )
        )
    return rows


def main(data, out, project, scope="all"):
    torch.set_num_threads(1)
    folder = project / "experiments"
    x, y, people = load_split(data, "train")
    raw, y_test, test_people = load_split(data, "test")
    train, val = next(GroupShuffleSplit(n_splits=1, test_size=5, random_state=38).split(x, y, people))
    manifest = json.loads((folder / "phase1/split_manifest.json").read_text())
    split_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    groups = {"train": people[train], "validation": people[val], "test": test_people}
    split_ok = (
        manifest["seed"] == 38
        and manifest["channels"] == CHANNELS
        and set(people).isdisjoint(test_people)
        and set(people[train]).isdisjoint(people[val])
    )
    for name, ids in groups.items():
        saved = manifest["splits"][name]
        split_ok = split_ok and np.unique(ids).tolist() == saved["subjects"] and len(ids) == saved["after"]
    mean = x[train].mean(axis=(0, 2), dtype=np.float64)
    std = x[train].std(axis=(0, 2), dtype=np.float64)
    differences = np.array([mean, std]) - np.array([manifest["mean"], manifest["std"]])
    scaler_diff = float(np.abs(differences).max())
    if not split_ok or not np.isfinite(scaler_diff) or scaler_diff > 1e-10:
        raise ValueError("Thứ tự kênh, tập người hoặc thống kê chuẩn hóa khác manifest")
    x_test = torch.from_numpy(
        (raw - mean.astype(np.float32)[None, :, None])
        / np.maximum(std.astype(np.float32), 1e-8)[None, :, None]
    )
    rows = []
    scopes = list(EXPERIMENTS) if scope == "all" else [scope]
    for name in scopes:
        batch = check_experiment(folder, name, x_test, y_test, test_people, split_hash)
        rows.extend(batch)
        print(name, len(batch), "checkpoints", flush=True)
    summary = dict(
        chia_tap_khop_manifest=split_ok,
        sai_lech_scaler_lon_nhat=scaler_diff,
        so_checkpoint=len(rows),
        so_du_doan=sum(r["so_du_doan"] for r in rows),
        so_du_doan_sai_khac=sum(r["sai_khac"] for r in rows),
        tat_ca_sha256_khop=all(r["sha256_khop"] for r in rows),
        tat_ca_so_tham_so_khop=all(r["so_tham_so"] == r["so_tham_so_de_cuong"] for r in rows),
        chenh_lech_macro_f1_lon_nhat=max(float(r["chenh_lech"]) for r in rows),
        torch=str(torch.__version__),
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "kiem_chung_checkpoint.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "tom_tat.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    if (
        not summary["tat_ca_so_tham_so_khop"]
        or summary["so_du_doan_sai_khac"]
        or summary["chenh_lech_macro_f1_lon_nhat"] > 1e-10
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="Thư mục UCI HAR Dataset có train/ và test/")
    parser.add_argument("out", type=Path)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument("--scope", choices=["all", *EXPERIMENTS], default="all")
    args = parser.parse_args()
    main(args.data, args.out, args.project, args.scope)
