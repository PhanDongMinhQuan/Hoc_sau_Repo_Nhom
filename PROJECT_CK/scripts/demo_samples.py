"""Trích 8 ví dụ minh họa của người 23 trong tập xác thực từ UCI HAR."""

import argparse
import json
from pathlib import Path

import numpy as np
from har_data import CHANNELS, development_masks, read_original

# Số dòng bắt đầu từ 1 trong tập train chính thức, không phải chỉ số của tập test.
LINES = (4799, 4839, 4829, 4728, 4713, 4766, 4838, 4695)


def export(root, out):
    manifest = json.loads(Path("experiments/phase1/split_manifest.json").read_text())
    signals, labels, people = read_original(root, "train")
    validation = development_masks(people, manifest)["validation"]
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for line in LINES:
        person = int(people[line - 1])
        if person != 23 or not validation[line - 1]:
            raise ValueError(f"Dòng {line} không thuộc tập xác thực dự kiến")
        file = f"uci_{line}.csv"
        np.savetxt(
            out / file, signals[line - 1].T, fmt="%.9g", delimiter=",", header=",".join(CHANNELS), comments=""
        )
        index.append(dict(line=line, person=person, activity=int(labels[line - 1]) + 1, file=file))
    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.data, args.out)
