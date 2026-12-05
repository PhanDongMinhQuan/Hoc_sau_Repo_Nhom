"""Run the phase-one CNN-GAP checkpoint on one unscaled UCI HAR window."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from har_data import CHANNELS, NAMES
from phase1 import baseline


def load_window(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header != CHANNELS:
            raise ValueError("Expected CSV header: " + ",".join(CHANNELS))
        values = np.array(list(reader), dtype=np.float32)
    if values.shape != (128, 9) or not np.isfinite(values).all():
        raise ValueError("Expected 128 rows of nine finite sensor values")
    return values


def predict(window, run):
    manifest = json.loads((run / "split_manifest.json").read_text())
    if manifest["channels"] != CHANNELS:
        raise ValueError("The scaler uses a different channel order")
    mean = np.array(manifest["mean"], dtype=np.float32)
    std = np.array(manifest["std"], dtype=np.float32)
    inputs = ((window - mean) / np.maximum(std, 1e-8)).T.copy()
    state = torch.load(run / "M0_smoke.pt", map_location="cpu", weights_only=True)
    model = baseline(state["config"]["dropout"]).eval()
    model.load_state_dict(state["model"])
    with torch.inference_mode():
        scores = model(torch.from_numpy(inputs).unsqueeze(0)).softmax(dim=1)[0]
    index = scores.argmax().item()
    return dict(activity_id=index + 1, activity=NAMES[index], softmax=dict(zip(NAMES, scores.tolist())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window_csv", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(predict(load_window(args.window_csv), args.run), indent=2))
