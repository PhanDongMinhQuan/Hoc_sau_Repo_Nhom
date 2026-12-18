"""Đánh giá các checkpoint đã khóa trên chín người test của UCI HAR."""

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from checkpoints import load_model, read_lock, read_rows
from har_data import NAMES, check_test_subjects, read_original, split_digest, standardize
from models import SIZES
from phase2 import now, write_csv, write_json
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

SEEDS = (38, 53, 91)


def macro_from_counts(cm):
    """Macro-F1 cho từng ma trận nhầm lẫn trên hai chiều cuối, kể cả khi thiếu lớp."""
    denom = cm.sum(-1) + cm.sum(-2)
    diag = cm.diagonal(axis1=-2, axis2=-1)
    return np.divide(2 * diag, denom, out=np.zeros_like(diag, dtype=float), where=denom != 0).mean(-1)


def evaluate(root, out, phase2, manifest_path, seeds=SEEDS):
    started = now()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    manifest = json.loads(manifest_path.read_text())
    split_hash = split_digest(manifest)
    expected = {f"{variant}_{seed}" for variant in SIZES for seed in seeds}
    locked = read_lock(phase2, expected)
    models = {name: load_model(phase2, lock, split_hash) for name, lock in locked.items()}
    raw, y, people = read_original(root, "test")
    check_test_subjects(people, manifest)
    ids = np.unique(people)
    x = torch.from_numpy(standardize(raw, manifest))
    order = np.random.default_rng(38).choice(len(y), 1000, replace=False)
    inputs = [x[i : i + 1] for i in order]
    counts, predictions, times = {}, {}, {}
    runs, classes, subjects = [], [], []
    for name, (model, epoch) in models.items():
        variant, seed_text = name.split("_")
        seed = int(seed_text)
        with torch.inference_mode():
            pred = torch.cat([model(b).argmax(1) for b in x.split(128)]).numpy()
            for b in inputs[:50]:
                model(b)
            elapsed = []
            for b in inputs:
                tick = time.perf_counter_ns()
                model(b)
                elapsed.append((time.perf_counter_ns() - tick) / 1e6)
        times[(variant, seed)] = elapsed
        predictions[name] = pred
        class_f1 = f1_score(y, pred, average=None, labels=range(6), zero_division=0)
        runs.append(
            dict(
                variant=variant,
                seed=seed,
                epoch=epoch,
                macro_f1=class_f1.mean(),
                accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                median_ms=np.median(elapsed),
                p95_ms=np.percentile(elapsed, 95),
            )
        )
        classes.extend(dict(variant=variant, seed=seed, activity=n, f1=f) for n, f in zip(NAMES, class_f1))
        per_person = []
        for person in ids:
            mask = people == person
            cm = confusion_matrix(y[mask], pred[mask], labels=range(6))
            per_person.append(cm)
            subjects.append(
                dict(
                    variant=variant,
                    seed=seed,
                    person=person,
                    n=mask.sum(),
                    errors=cm.sum() - cm.trace(),
                    macro_f1=macro_from_counts(cm),
                )
            )
        counts[(variant, seed)] = np.stack(per_person)
        np.testing.assert_allclose(macro_from_counts(sum(per_person)), class_f1.mean())
    write_csv(out / "test_runs.csv", runs)
    write_csv(out / "test_classes.csv", classes)
    write_csv(out / "test_subjects.csv", subjects)
    write_csv(
        out / "test_predictions.csv",
        [
            dict(
                line=i + 1,
                person=people[i],
                actual_id=y[i] + 1,
                **{name: int(p[i]) + 1 for name, p in predictions.items()},
            )
            for i in range(len(y))
        ],
    )
    # Cùng một lần lấy mẫu chín người cho mọi mô hình và seed để giữ so sánh ghép cặp.
    weights = np.random.default_rng(38).multinomial(len(ids), [1 / len(ids)] * len(ids), size=2000)
    boot, summary = {}, []
    train_runs = read_rows(phase2 / "main_runs.csv")
    for variant in SIZES:
        matrices = np.stack([counts[variant, s] for s in seeds])
        boot[variant] = macro_from_counts(np.einsum("bp,spij->bsij", weights, matrices)).mean(1)
        group = [r for r in runs if r["variant"] == variant]
        scores = [r["macro_f1"] for r in group]
        all_times = np.concatenate([times[variant, s] for s in seeds])
        summary.append(
            dict(
                variant=variant,
                macro_f1=np.mean(scores),
                sd=np.std(scores, ddof=1),
                accuracy=np.mean([r["accuracy"] for r in group]),
                balanced_accuracy=np.mean([r["balanced_accuracy"] for r in group]),
                params=SIZES[variant],
                median_ms=np.median(all_times),
                p95_ms=np.percentile(all_times, 95),
                mean_train_epoch_seconds_total=np.mean(
                    [float(r["epoch_seconds"]) for r in train_runs if r["variant"] == variant]
                ),
            )
        )
    write_csv(out / "test_summary.csv", summary)
    comparisons = []
    for variant in ("M0", "M1", "A1", "A2"):
        diffs = [
            macro_from_counts(counts["F", s].sum(0)) - macro_from_counts(counts[variant, s].sum(0))
            for s in seeds
        ]
        lo, hi = np.percentile(boot["F"] - boot[variant], [2.5, 97.5])
        comparisons.append(
            dict(
                comparison="F-" + variant,
                delta=np.mean(diffs),
                lower95=lo,
                upper95=hi,
                **{f"seed_{s}": v for s, v in zip(seeds, diffs)},
                practical=bool(np.mean(diffs) >= 0.01 and min(diffs) > 0),
            )
        )
    write_csv(out / "paired_bootstrap.csv", comparisons)
    example = plot_examples(out, raw, y, people, predictions["F_38"])
    write_json(
        out / "evaluation.json",
        dict(
            started=started,
            ended=now(),
            cpu=platform.processor(),
            torch=str(torch.__version__),
            threads=1,
            latency_batch=1,
            warmup=50,
            measurements_per_run=1000,
            bootstrap_draws=2000,
            bootstrap_seed=38,
            test_subjects=ids.tolist(),
            split_sha256=split_hash,
            **example,
        ),
    )


def plot_examples(out, raw, y, people, predictions):
    """Tìm lỗi phổ biến nhất của F seed 38 và ví dụ dự đoán đúng cùng nhãn."""
    cm = confusion_matrix(y, predictions, labels=range(6))
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ConfusionMatrixDisplay(cm, display_labels=NAMES).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("CNN-GRU · test · seed 38")
    fig.savefig(out / "test_confusion.png", dpi=160)
    plt.close(fig)

    np.fill_diagonal(cm, 0)
    if not cm.any():
        return {"common_error": None}
    actual, predicted = np.unravel_index(cm.argmax(), cm.shape)
    wrong = np.flatnonzero((y == actual) & (predictions == predicted))[0]
    correct = np.flatnonzero((y == actual) & (predictions == actual))
    examples = [wrong]
    if correct.size:
        examples.append(correct[0])
    fig, axes = plt.subplots(
        len(examples), 1, figsize=(8, 5), layout="constrained", sharex=True, squeeze=False
    )
    for ax, i in zip(axes.flat, examples):
        ax.plot(np.arange(128) / 50, raw[i, 3:6].T)
        ax.set(
            title=f"Test #{i + 1} · subject {people[i]} · {NAMES[y[i]]} → {NAMES[predictions[i]]}",
            ylabel="Total acceleration (g)",
        )
    axes[0, 0].legend(["x", "y", "z"], ncol=3)
    axes[-1, 0].set_xlabel("Time (s)")
    fig.savefig(out / "test_examples.png", dpi=160)
    plt.close(fig)
    return dict(
        example_error_line=int(wrong + 1),
        example_correct_line=int(correct[0] + 1) if correct.size else None,
        common_error=dict(actual=NAMES[actual], predicted=NAMES[predicted], count=int(cm[actual, predicted])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--phase2", type=Path, default=Path("experiments/phase2"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase1/split_manifest.json"))
    args = parser.parse_args()
    evaluate(args.data, args.out, args.phase2, args.manifest)
