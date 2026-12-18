"""Tổng hợp lỗi theo người, lịch sử xác thực A2 và ba ablation trên CPU."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from har_data import NAMES as ORDER
from matplotlib.colors import LinearSegmentedColormap

LABELS = ["Đi bộ", "Lên thang", "Xuống thang", "Ngồi", "Đứng", "Nằm"]
TEAL, RUST, INK = "#0F5E63", "#B3452E", "#19383E"


def subject_errors(experiments, out, figures):
    data = pd.read_csv(experiments / "phase3/test_predictions.csv")
    rows, matrices, counts = [], {}, []
    for person, sample in data.groupby("person"):
        matrix = np.zeros((6, 6), dtype=int)
        for seed in (38, 53, 91):
            np.add.at(matrix, (sample.actual_id.to_numpy() - 1, sample[f"F_{seed}"].to_numpy() - 1), 1)
        matrices[person] = matrix
        for i, label in enumerate(ORDER):
            counts.append(dict(person=person, actual=label, **dict(zip(ORDER, matrix[i]))))
        errors = matrix.sum() - matrix.trace()
        sit_stand = matrix[3, 4] + matrix[4, 3]
        rows.append(
            dict(
                person=person,
                windows=len(sample),
                predictions=int(matrix.sum()),
                errors=errors,
                sit_stand=sit_stand,
                other_errors=errors - sit_stand,
                standing_as_sitting=matrix[4, 3],
                sitting_as_standing=matrix[3, 4],
                upstairs_as_downstairs=matrix[1, 2],
            )
        )
    pd.DataFrame(rows).to_csv(out / "loi_theo_nguoi.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "ma_tran_theo_nguoi.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), layout="constrained")
    for ax, person in zip(axes, (9, 10)):
        matrix = matrices[person]
        rates = matrix / matrix.sum(axis=1, keepdims=True)
        # Màu biểu thị tỷ lệ theo hàng. Số trong ô là số dự đoán, gộp ba seed.
        signed = np.where(np.eye(6), rates, -rates)
        palette = LinearSegmentedColormap.from_list("errors", [RUST, "#FCFBF7", TEAL])
        ax.imshow(signed, cmap=palette, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(6), LABELS, rotation=27, ha="right")
        ax.set_yticks(range(6), LABELS)
        ax.set(xlabel="Dự đoán", ylabel="Nhãn thật")
        ax.set_title(
            f"Người {person}   ·   {matrix.sum() - matrix.trace()} lỗi / {matrix.sum()} dự đoán",
            color=INK,
            fontsize=14,
            weight="bold",
            pad=10,
        )
        ax.tick_params(length=0, pad=6)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for i, j in np.ndindex(matrix.shape):
            color = "white" if rates[i, j] > 0.61 else (INK if i == j else "#8A331F")
            if matrix[i, j]:
                ax.text(
                    j, i, str(matrix[i, j]), ha="center", va="center", weight="bold", color=color, size=13
                )
            else:
                ax.text(j, i, "0", ha="center", va="center", color="#929C9A", size=10)
    fig.savefig(figures / "f17_loi_nguoi_9_10.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def epoch_limit(experiments, out):
    rows = []
    for seed in (38, 53, 91, 64, 77):
        history = pd.read_csv(experiments / f"bo_sung_cpu/main/A2_{seed}/epochs.csv")
        first = history.loc[history.epoch <= 60]
        early = first.loc[first.val_macro_f1.idxmax()]
        best = history.loc[history.val_macro_f1.idxmax()]
        rows.append(
            dict(
                seed=seed,
                epochs=len(history),
                best_epoch_60=int(early.epoch),
                val_60=early.val_macro_f1,
                best_epoch_100=int(best.epoch),
                val_100=best.val_macro_f1,
                gain=best.val_macro_f1 - early.val_macro_f1,
            )
        )
    pd.DataFrame(rows).to_csv(out / "a2_tran_epoch.csv", index=False)


def ablations(experiments, out, figures):
    folders = [experiments / name / "test" for name in ("bo_sung_cpu", "ablation_a3")]
    scores = pd.concat([pd.read_csv(p / "test_classes.csv") for p in folders])
    f1 = scores.groupby(["activity", "variant"]).f1.mean().unstack().loc[ORDER, ["F", "A1", "A2", "A3"]]
    diffs = pd.concat([pd.read_csv(p / "paired_bootstrap.csv") for p in folders]).set_index("comparison")
    names = ["A1", "A2", "A3"]
    for name in names:
        f1["F-" + name] = f1.F - f1[name]
        np.testing.assert_allclose(f1["F-" + name].mean(), diffs.loc["F-" + name, "delta"])
    f1.to_csv(out / "f1_theo_hoat_dong_cpu.csv")
    fig, ax = plt.subplots(figsize=(11.2, 4.05), layout="constrained")
    x = np.arange(len(LABELS))
    for offset, name, desc, color in zip(
        (-1, 0, 1), names, ("Con quay", "GT toàn phần", "GT cơ thể"), ("#DE9158", TEAL, "#5360A0")
    ):
        ax.bar(x + offset * 0.24, f1["F-" + name], 0.225, label=f"{name} · {desc}", color=color)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x, LABELS)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E7E6")
    ax.set_ylabel("Chênh lệch F1 (F trừ biến thể)")
    ax.legend(loc="upper left", frameon=False)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.yaxis.set_major_formatter(lambda value, pos: f"{value:.2f}".replace(".", ","))
    fig.savefig(figures / "f18_ablation_cpu.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("figures", type=Path)
    parser.add_argument("--experiments", type=Path, default=Path("experiments"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12, "text.color": INK})
    subject_errors(args.experiments, args.out, args.figures)
    epoch_limit(args.experiments, args.out)
    ablations(args.experiments, args.out, args.figures)
