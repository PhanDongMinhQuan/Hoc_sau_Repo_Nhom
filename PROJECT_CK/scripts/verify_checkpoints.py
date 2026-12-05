"""Kiểm chứng độc lập 15 checkpoint chính trên tập test.

Mô hình trong tệp này được viết lại theo mô tả của đề cương, không import
HARModel từ phase2.py. Nếu nạp được trọng số và tính ra cùng Macro-F1 với
experiments/phase3/test_runs.csv thì kiến trúc đã cài đặt khớp đề cương và
bảng kết quả test được tạo từ đúng các checkpoint đã khóa.

Chạy từ thư mục PROJECT_CK:
    python scripts/verify_checkpoints.py "data/UCI HAR Dataset" experiments/kiem_chung_doc_lap
"""
import argparse
import sys
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

CHANNELS = [f"{s}_{a}" for s in ("body_acc", "total_acc", "body_gyro") for a in "xyz"]
VARIANTS = ("M0", "M1", "F", "A1", "A2")
SEEDS = ("38", "53", "91")
EXPECTED_PARAMS = {"M0": 12358, "M1": 37190, "F": 37318, "A1": 37318, "A2": 37318}
MASKED = {"A1": slice(6, 9), "A2": slice(3, 6)}  # body_gyro / total_acc sau chuẩn hóa


class ProposalNet(nn.Module):
    """Kiến trúc theo mục 4.1 của đề cương."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.encoder = nn.Sequential(
            nn.Conv1d(9, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.3))
        self.head = nn.Linear(64, 6)
        if variant == "M1":
            self.temporal = nn.Sequential(nn.Conv1d(64, 192, 1), nn.ReLU(),
                                          nn.Conv1d(192, 64, 1), nn.ReLU())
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
    x = np.stack([np.loadtxt(folder / "Inertial Signals" / f"{c}_{split}.txt", dtype=np.float32)
                  for c in CHANNELS], axis=1)
    y = np.loadtxt(folder / f"y_{split}.txt", dtype=int) - 1
    subjects = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)
    return x, y, subjects


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main(data, out, project):
    out.mkdir(parents=True, exist_ok=True)
    x, y, subjects = load_split(data, "train")
    x_test, y_test, _ = load_split(data, "test")

    # 1. Tự chia lại theo người và tự tính lại scaler, so với manifest đã lưu.
    train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=5, random_state=38)
                              .split(x, y, subjects))
    manifest = json.loads((project / "experiments/phase1/split_manifest.json").read_text())
    mean = x[train_idx].mean(axis=(0, 2), dtype=np.float64)
    std = x[train_idx].std(axis=(0, 2), dtype=np.float64)
    split_ok = sorted(map(int, set(subjects[val_idx]))) == manifest["splits"]["validation"]["subjects"]
    scaler_diff = float(max(np.abs(mean - manifest["mean"]).max(), np.abs(std - manifest["std"]).max()))

    x_test = (x_test - mean[None, :, None]) / np.maximum(std, 1e-8)[None, :, None]
    x_test = torch.from_numpy(x_test.astype(np.float32))

    # 2. Nạp từng checkpoint vào mô hình viết lại, so mã băm và Macro-F1 test.
    locked = {r["run"]: r["sha256"] for r in read_csv(project / "experiments/phase2/main_checkpoints.csv")}
    reported = {(r["variant"], r["seed"]): float(r["macro_f1"])
                for r in read_csv(project / "experiments/phase3/test_runs.csv")}
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            path = project / f"experiments/phase2/main/{variant}_{seed}/best.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            model = ProposalNet(variant).eval()
            model.load_state_dict(state["model"])  # strict: tên và kích thước lớp phải khớp
            with torch.inference_mode():
                pred = torch.cat([model(b) for b in x_test.split(512)]).argmax(1).numpy()
            f1 = f1_score(y_test, pred, labels=range(6), average="macro", zero_division=0)
            rows.append(dict(
                run=f"{variant}_{seed}",
                sha256_khop=hashlib.sha256(path.read_bytes()).hexdigest().upper() == locked[f"{variant}_{seed}"],
                so_tham_so=sum(p.numel() for p in model.parameters()),
                so_tham_so_de_cuong=EXPECTED_PARAMS[variant],
                epoch_chon=state["epoch"],
                macro_f1_tinh_lai=round(f1, 6),
                macro_f1_bao_cao=round(reported[(variant, seed)], 6),
                chenh_lech=f"{abs(f1 - reported[(variant, seed)]):.1e}"))

    with (out / "kiem_chung_checkpoint.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        chia_tap_khop_manifest=split_ok,
        sai_lech_scaler_lon_nhat=scaler_diff,
        so_checkpoint=len(rows),
        tat_ca_sha256_khop=all(r["sha256_khop"] for r in rows),
        tat_ca_so_tham_so_khop=all(r["so_tham_so"] == r["so_tham_so_de_cuong"] for r in rows),
        chenh_lech_macro_f1_lon_nhat=max(float(r["chenh_lech"]) for r in rows),
        torch=torch.__version__)
    (out / "tom_tat.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in rows:
        print(row["run"], row["macro_f1_tinh_lai"], row["macro_f1_bao_cao"], row["sha256_khop"])
    print(json.dumps(summary, ensure_ascii=False))
    ok = (split_ok and summary["tat_ca_sha256_khop"] and summary["tat_ca_so_tham_so_khop"]
          and summary["chenh_lech_macro_f1_lon_nhat"] < 1e-6)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="Thư mục UCI HAR Dataset có train/ và test/")
    parser.add_argument("out", type=Path)
    parser.add_argument("--project", type=Path, default=Path("."))
    args = parser.parse_args()
    main(args.data, args.out, args.project)
