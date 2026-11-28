"""Read the FER2013 challenge CSV without changing its official split or row order."""
from pathlib import Path
import csv
import hashlib
import io
import zipfile
import numpy as np

LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
SPLITS = {"Training": "train", "PublicTest": "valid", "PrivateTest": "test"}

def prepare(source, output):
    source, output = Path(source), Path(output)
    images = {key: [] for key in SPLITS.values()}
    labels = {key: [] for key in images}
    with zipfile.ZipFile(source) as archive:
        member, = [n for n in archive.namelist() if Path(n).name.lower() == "fer2013.csv"]
        with archive.open(member) as stream, io.TextIOWrapper(stream, encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                split = SPLITS[row["Usage"]]
                label = int(row["emotion"])
                pixels = np.fromstring(row["pixels"], sep=" ", dtype=np.int16)
                if pixels.size != 2304 or pixels.min() < 0 or pixels.max() > 255 or not 0 <= label < 7:
                    raise ValueError("Invalid FER2013 row")
                images[split].append(pixels.astype(np.uint8).reshape(48, 48))
                labels[split].append(label)
    counts = [len(images[k]) for k in ("train", "valid", "test")]
    if counts != [28709, 3589, 3589]:
        raise ValueError(f"Unexpected split sizes: {counts}")
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"x_{k}": np.stack(v) for k, v in images.items()}
    arrays.update({f"y_{k}": np.asarray(v, dtype=np.int64) for k, v in labels.items()})
    with source.open("rb") as stream:
        arrays["source_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    np.savez(output, **arrays)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("zip")
    parser.add_argument("output")
    args = parser.parse_args()
    prepare(args.zip, args.output)

