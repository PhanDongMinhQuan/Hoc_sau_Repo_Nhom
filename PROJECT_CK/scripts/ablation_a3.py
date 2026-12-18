"""A3 (khám phá sau khi mở test): che body_acc, đối chiếu F trên cùng 5 seed CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from checkpoints import load_model, read_lock, read_rows
from evaluate_test import macro_from_counts
from har_data import NAMES, check_test_subjects, read_original, split_digest, standardize
from phase2 import load_data, lock_checkpoints, train, write_csv, write_json
from phase4_bo_sung import LIMIT, SEEDS, sha
from sklearn.metrics import confusion_matrix, f1_score


def compare(root, out, manifest, reference):
    """Chỉ đọc tập test sau khi khóa cả năm checkpoint theo điểm xác thực."""
    locks = read_lock(out, {f"A3_{s}" for s in SEEDS})
    digest = split_digest(manifest)
    models = {name: load_model(out, lock, digest) for name, lock in locks.items()}
    raw, labels, people = read_original(root, "test")
    check_test_subjects(people, manifest)
    ids = np.unique(people)
    ref = read_rows(reference / "test/test_predictions.csv")
    identity = [(int(r["line"]), int(r["person"]), int(r["actual_id"])) for r in ref]
    if identity != list(zip(range(1, len(labels) + 1), people, labels + 1)):
        raise ValueError("Nhãn, mã người hoặc thứ tự mẫu của F khác dữ liệu UCI")
    x = torch.from_numpy(standardize(raw, manifest))
    torch.set_num_threads(1)
    draws = np.random.default_rng(38).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=2000)
    test = out / "test"
    test.mkdir(exist_ok=True)
    rows, classes, boot, predictions = [], [], [], {}
    for seed in SEEDS:
        name = f"A3_{seed}"
        model, epoch = models[name]
        with torch.inference_mode():
            pred = torch.cat([model(b).argmax(1) for b in x.split(128)]).numpy()
        predictions[name] = pred
        base = np.array([int(r[f"F_{seed}"]) - 1 for r in ref])
        if not np.isin(base, np.arange(6)).all():
            raise ValueError(f"F_{seed}: nhãn dự đoán nằm ngoài sáu hoạt động")
        scores = f1_score(labels, pred, labels=range(6), average=None, zero_division=0)
        baseline = f1_score(labels, base, labels=range(6), average="macro", zero_division=0)
        rows.append(
            dict(
                variant="A3",
                seed=seed,
                epoch=epoch,
                macro_f1=scores.mean(),
                f_macro_f1=baseline,
                delta=baseline - scores.mean(),
                accuracy=np.mean(pred == labels),
            )
        )
        classes.extend(dict(variant="A3", seed=seed, activity=n, f1=v) for n, v in zip(NAMES, scores))

        # Một lượt bootstrap dùng cùng trọng số theo người cho cả hai mô hình và mọi seed.
        paired = []
        for values in (base, pred):
            per_person = np.stack(
                [
                    confusion_matrix(labels[people == subject], values[people == subject], labels=range(6))
                    for subject in ids
                ]
            )
            paired.append(macro_from_counts(np.einsum("bp,pij->bij", draws, per_person)))
        boot.append(paired[0] - paired[1])
    write_csv(test / "test_runs.csv", rows)
    write_csv(test / "test_classes.csv", classes)
    write_csv(
        test / "test_predictions.csv",
        [
            dict(
                line=i + 1,
                person=people[i],
                actual_id=labels[i] + 1,
                **{k: int(v[i]) + 1 for k, v in predictions.items()},
            )
            for i in range(len(labels))
        ],
    )
    low, high = np.percentile(np.mean(boot, axis=0), [2.5, 97.5])
    delta = np.array([r["delta"] for r in rows])
    scores = [r["macro_f1"] for r in rows]
    summary = dict(
        comparison="F-A3",
        macro_f1=np.mean(scores),
        sd=np.std(scores, ddof=1),
        delta=delta.mean(),
        lower95=low,
        upper95=high,
        positive_seeds=int(sum(delta > 0)),
        **{f"seed_{s}": v for s, v in zip(SEEDS, delta)},
    )
    write_csv(test / "paired_bootstrap.csv", [summary])
    print(summary)


def run(root, out, manifest_path, reference, resume):
    manifest = json.loads(manifest_path.read_text())
    digest = split_digest(manifest)
    cpu = json.loads((reference / "protocol.json").read_text())
    if (
        cpu["split_sha256"] != digest
        or cpu["seeds"] != list(SEEDS)
        or cpu["max_epochs"] != LIMIT
        or cpu["device"] != "cpu"
        or not cpu["deterministic"]
        or cpu["patience"] != 8
    ):
        raise ValueError("Cần chọn đợt CPU năm seed, cùng cách chia và trần epoch")
    protocol = {
        **cpu,
        "purpose": "Exploratory A3 after test, compared to F on CPU",
        "torch": str(torch.__version__),
        "masked_channels": manifest["channels"][:3],
        "reference_predictions_sha256": sha(reference / "test/test_predictions.csv"),
        "bootstrap_seed": 38,
        "bootstrap_draws": 2000,
    }
    if out.exists() and any(out.iterdir()):
        previous = out / "protocol.json"
        if not resume or not previous.exists() or json.loads(previous.read_text()) != protocol:
            raise ValueError("Chọn thư mục mới hoặc dùng --resume với cùng cấu hình")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "protocol.json", protocol)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(cpu["threads"])
    data = load_data(root, manifest, torch.device("cpu"))
    runs = []
    for seed in SEEDS:
        runs.append(
            train(out / "main" / f"A3_{seed}", "A3", cpu["lr"], cpu["dropout"], seed, LIMIT, data, digest)
        )
        write_csv(out / "main_runs.csv", runs)
    lock_checkpoints(out, runs)
    compare(root, out, manifest, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase1/split_manifest.json"))
    parser.add_argument("--reference", type=Path, default=Path("experiments/bo_sung_cpu"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.data, args.out, args.manifest, args.reference, args.resume)
