"""Đối chiếu với ba mô hình cổ điển trên 561 đặc trưng có sẵn của UCI HAR.

Cả ba dùng cùng 16 người train, 5 người chọn siêu tham số và 9 người test.
StandardScaler nằm trong pipeline để chỉ học từ các hàng của tập train.
"""

import argparse
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from evaluate_test import macro_from_counts
from har_data import NAMES, check_test_subjects, development_masks, read_ids
from phase2 import now, write_csv, write_json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

GRID = {
    "LogReg": [dict(C=c) for c in (0.01, 0.1, 1, 10)],
    "LinearSVM": [dict(C=c) for c in (0.001, 0.01, 0.1, 1)],
    "RBF-SVM": [
        dict(C=c, gamma=g) for c, g in itertools.product((1, 10, 100, 1000), (1e-5, 1e-4, 1e-3, 1e-2))
    ],
}


def build(name, params):
    if name == "LogReg":
        clf = LogisticRegression(max_iter=5000, **params)
    elif name == "LinearSVM":
        clf = LinearSVC(max_iter=20000, dual="auto", **params)
    elif name == "RBF-SVM":
        clf = SVC(kernel="rbf", **params)
    else:
        raise ValueError(f"Không có mô hình {name}")
    return make_pipeline(StandardScaler(), clf)


def read(root, part):
    x = np.loadtxt(root / part / f"X_{part}.txt", dtype=np.float32)
    y, subjects = read_ids(root / part, part)
    if x.shape != (len(y), 561) or not np.isfinite(x).all():
        raise ValueError(f"{part}: cần một hàng 561 đặc trưng hữu hạn cho mỗi nhãn")
    return x, y, subjects


def run(root, out, manifest_path):
    started = now()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    x, y, people = read(root, "train")
    xt, yt, test_people = read(root, "test")
    masks = development_masks(people, manifest)
    train, validation = masks["train"], masks["validation"]
    check_test_subjects(test_people, manifest)

    search, results, classes, subjects = [], [], [], []
    ids = np.unique(test_people)
    weights = np.random.default_rng(38).multinomial(len(ids), [1 / len(ids)] * len(ids), size=2000)
    for name, grid in GRID.items():
        best = None
        for params in grid:
            model = build(name, params).fit(x[train], y[train])
            score = f1_score(y[validation], model.predict(x[validation]), average="macro")
            search.append(dict(model=name, params=json.dumps(params), val_macro_f1=score))
            if best is None or score > best[0]:
                best = (score, params)
        tick = time.perf_counter()
        model = build(name, best[1]).fit(x[train], y[train])
        fit_s = time.perf_counter() - tick
        pred = model.predict(xt)
        rows = xt[np.random.default_rng(38).choice(len(yt), 300, replace=False)]
        for r in rows[:30]:
            model.predict(r[None])
        lat = []
        for r in rows:
            tick = time.perf_counter_ns()
            model.predict(r[None])
            lat.append((time.perf_counter_ns() - tick) / 1e6)
        cms = np.stack(
            [confusion_matrix(yt[test_people == p], pred[test_people == p], labels=range(6)) for p in ids]
        )
        boot = macro_from_counts(np.einsum("bp,pij->bij", weights, cms))
        class_f1 = f1_score(yt, pred, average=None, labels=range(6))
        results.append(
            dict(
                model=name,
                params=json.dumps(best[1]),
                val_macro_f1=best[0],
                test_macro_f1=class_f1.mean(),
                lower95=np.percentile(boot, 2.5),
                upper95=np.percentile(boot, 97.5),
                accuracy=accuracy_score(yt, pred),
                balanced_accuracy=balanced_accuracy_score(yt, pred),
                fit_seconds=fit_s,
                median_ms=np.median(lat),
                sit_stand_errors=int(cms.sum(0)[3, 4] + cms.sum(0)[4, 3]),
                errors=int((pred != yt).sum()),
            )
        )
        classes.extend(dict(model=name, activity=n, f1=f) for n, f in zip(NAMES, class_f1))
        subjects.extend(
            dict(model=name, person=int(p), macro_f1=macro_from_counts(c)) for p, c in zip(ids, cms)
        )
        print(name, best[1], round(best[0], 4), round(class_f1.mean(), 4), flush=True)
    write_csv(out / "tim_sieu_tham_so.csv", search)
    write_csv(out / "ket_qua_test.csv", results)
    write_csv(out / "f1_theo_lop.csv", classes)
    write_csv(out / "f1_theo_nguoi.csv", subjects)
    write_json(
        out / "moi_truong.json",
        dict(
            started=started,
            ended=now(),
            python=platform.python_version(),
            sklearn=sklearn.__version__,
            cpu=platform.processor(),
            features=int(x.shape[1]),
            train_rows=int(train.sum()),
            validation_rows=int(validation.sum()),
            test_rows=int(len(yt)),
            bootstrap_draws=2000,
            bootstrap_seed=38,
            latency="batch 1, 300 runs after 30 warm-up",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase1/split_manifest.json"))
    args = parser.parse_args()
    run(args.data, args.out, args.manifest)
