"""Count exact overlaps with earlier splits and score the locked predictions on remaining images."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

def digests(images):
    return [hashlib.sha256(image.tobytes()).digest() for image in images]

def audit(cache,predictions):
    with np.load(cache) as data:
        earlier=set(digests(data["x_train"])) | set(digests(data["x_valid"]))
        keep=np.asarray([h not in earlier for h in digests(data["x_test"])])
        y=data["y_test"]
    with predictions.open() as stream:
        rows=list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(r["private_index"]) for r in rows],np.arange(len(y)))
    np.testing.assert_array_equal([int(r["label"]) for r in rows],y)
    pred=np.asarray([int(r["prediction"]) for r in rows])
    return dict(exact_matches=int((~keep).sum()),remaining=int(keep.sum()),
                correct=int((y[keep]==pred[keep]).sum()),accuracy=float((y[keep]==pred[keep]).mean()))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("predictions",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    report=json.dumps(audit(a.cache,a.predictions),indent=2)
    print(report)
    if a.output:
        a.output.write_text(report,encoding="utf-8")

