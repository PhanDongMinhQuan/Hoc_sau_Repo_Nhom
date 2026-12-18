"""Suy luận trên một cửa sổ CSV bằng một trong 15 checkpoint của đợt chính."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from checkpoints import load_model, read_lock
from har_data import CHANNELS, NAMES, split_digest, standardize

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def load_window(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return parse_window(stream)


def parse_window(stream):
    reader = csv.reader(stream, strict=True)
    if next(reader, None) != CHANNELS:
        raise ValueError("Thứ tự cột cần dùng là " + ", ".join(CHANNELS))
    rows = list(reader)
    if len(rows) != 128 or any(len(row) != len(CHANNELS) for row in rows):
        raise ValueError("CSV cần đúng 128 dòng dữ liệu, mỗi dòng 9 số.")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.array(rows, dtype=np.float32)
    except ValueError as exc:
        raise ValueError("Mỗi ô cần chứa một số, dùng dấu chấm thập phân.") from exc
    if not np.isfinite(values).all():
        raise ValueError("Tín hiệu cần có giá trị hữu hạn ở cả 9 kênh.")
    return values


def predict_scores(window, models, manifest):
    """Chuẩn hóa một lần rồi chấm cùng cửa sổ trên các mô hình ở chế độ eval."""
    inputs = standardize(window.T, manifest).copy()
    batch = torch.from_numpy(inputs).unsqueeze(0)
    with torch.inference_mode():
        scores = torch.cat([model(batch).softmax(dim=1) for model in models])
    if not torch.isfinite(scores).all():
        raise ValueError("Biên độ tín hiệu vượt phạm vi tính toán. Hãy kiểm tra đơn vị và dữ liệu CSV.")
    return scores.numpy()


def prediction(scores):
    index = int(scores.argmax())
    return dict(activity_id=index + 1, activity=NAMES[index], softmax=dict(zip(NAMES, scores.tolist())))


def predict(window, run, experiments=EXPERIMENTS):
    folder = experiments / "phase2"
    manifest = json.loads((experiments / "phase1/split_manifest.json").read_text())
    locks = read_lock(folder)
    if run not in locks:
        raise ValueError("Chọn mã lượt trong main_checkpoints.csv: " + ", ".join(sorted(locks)))
    model, _ = load_model(folder, locks[run], split_digest(manifest))
    scores = predict_scores(window, [model], manifest)[0]
    return dict(run=run, **prediction(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window_csv", type=Path)
    parser.add_argument("--run", default="F_38", help="Mã lượt huấn luyện, ví dụ F_38 hoặc M0_91")
    args = parser.parse_args()
    try:
        result = predict(load_window(args.window_csv), args.run)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
