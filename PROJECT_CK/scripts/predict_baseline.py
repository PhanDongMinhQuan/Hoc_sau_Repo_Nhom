"""Dự đoán một cửa sổ CSV chưa chuẩn hóa bằng CNN-GAP của giai đoạn 1."""

import argparse
import csv
import json
from pathlib import Path

import torch
from models import baseline
from predict import load_window, parse_window, predict_scores, prediction

__all__ = ["load_window", "parse_window", "predict"]


def predict(window, run):
    manifest = json.loads((run / "split_manifest.json").read_text())
    state = torch.load(run / "M0_smoke.pt", map_location="cpu", weights_only=True)
    model = baseline(state["config"]["dropout"]).eval()
    model.load_state_dict(state["model"])
    return prediction(predict_scores(window, [model], manifest)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window_csv", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        result = predict(load_window(args.window_csv), args.run)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
