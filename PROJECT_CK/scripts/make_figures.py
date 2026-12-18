"""Dựng hình 1–14 từ UCI HAR và kết quả đã lưu. Hình 15 dùng ảnh chụp ứng dụng."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from checkpoints import read_rows as rows
from har_data import NAMES as ACT_EN
from har_data import read_original
from matplotlib.patches import FancyBboxPatch, Patch
from PIL import Image

TEAL, TEAL_L, ORANGE, INK, GREY, LIGHT = "#0F5E63", "#5FA8A4", "#C8553D", "#1F2933", "#8A949E", "#E7ECEB"
VCOL = {"M0": "#8A949E", "M1": "#B7A97E", "F": TEAL, "A1": "#5FA8A4", "A2": ORANGE}
VNAME = {
    "M0": "M0 CNN-GAP",
    "M1": "M1 CNN-MLP-GAP",
    "F": "F CNN-GRU",
    "A1": "A1 bỏ con quay",
    "A2": "A2 bỏ gia tốc TP",
}
ACT_VI = ["Đi bộ", "Lên cầu thang", "Xuống cầu thang", "Ngồi", "Đứng", "Nằm"]
VARS = ["M0", "M1", "F", "A1", "A2"]
SEEDS = ["38", "53", "91"]


def vn(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def save(out, fig, name):
    fig.savefig(out / f"{name}.png", facecolor="white")
    plt.close(fig)


def comma_axis(ax, axis="y", d=2):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: vn(v, d))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def class_distribution(exp, out):
    cc = defaultdict(dict)
    for r in rows(exp / "phase1/class_counts.csv"):
        cc[r["split"]][r["activity"]] = int(r["samples"])
    splits = [
        ("train", "Huấn luyện (16 người)", TEAL),
        ("validation", "Xác thực (5 người)", TEAL_L),
        ("test", "Kiểm tra (9 người)", ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    x = np.arange(6)
    for i, (k, lab, c) in enumerate(splits):
        vals = [cc[k][a] for a in ACT_EN]
        ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=lab, color=c)
    ax.set_xticks(x, [a.replace(" cầu", "\ncầu") for a in ACT_VI])
    ax.set_ylabel("Số cửa sổ")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.grid(axis="y", color=LIGHT)
    ax.set_axisbelow(True)
    save(out, fig, "f01_phan_bo_lop")


def windows_per_person(exp, out):
    sub = rows(exp / "phase1/development_subject_counts.csv")
    test_sub = defaultdict(int)
    for r in rows(exp / "phase3/test_subjects.csv"):
        if r["variant"] == "F" and r["seed"] == "38":
            test_sub[int(r["person"])] = int(r["n"])
    items = [(int(r["subject"]), int(r["total"]), r["split"]) for r in sub] + [
        (k, v, "test") for k, v in test_sub.items()
    ]
    items.sort()
    fig, ax = plt.subplots(figsize=(8.2, 2.9))
    col = {"train": TEAL, "validation": TEAL_L, "test": ORANGE}
    ax.bar([str(s) for s, _, _ in items], [n for _, n, _ in items], color=[col[sp] for _, _, sp in items])
    ax.set_xlabel("Mã người tham gia")
    ax.set_ylabel("Số cửa sổ")
    ax.legend(
        handles=[
            Patch(color=col[sp], label=lab)
            for sp, lab in (("train", "Huấn luyện"), ("validation", "Xác thực"), ("test", "Kiểm tra"))
        ],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
    )
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="y", color=LIGHT)
    ax.set_axisbelow(True)
    save(out, fig, "f02_cua_so_theo_nguoi")


def signal_examples(data, out):
    xtr, ytr, _ = read_original(data, "train")
    t = np.arange(128) / 50
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.2), sharex=True)
    rng = np.random.default_rng(38)
    for k in range(6):
        i = rng.choice(np.where(ytr == k)[0])
        for j, (lo, title) in enumerate(((3, "Gia tốc toàn phần (g)"), (6, "Con quay (rad/s)"))):
            ax = axes[j, k]
            for c, cl in zip(range(3), (TEAL, ORANGE, GREY)):
                ax.plot(t, xtr[i, lo + c], color=cl, lw=1.1, label="xyz"[c])
            if j == 0:
                ax.set_title(ACT_VI[k])
            if k == 0:
                ax.set_ylabel(title, fontsize=10)
            ax.tick_params(labelsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Thời gian (s)", fontsize=10)
    fig.tight_layout()
    handles, _ = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, ["trục x", "trục y", "trục z"], ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.06)
    )
    save(out, fig, "f03_tin_hieu_mau")


def architecture(out):
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x0, y0, w, h, text, fc, tc="white", fs=12):
        ax.add_patch(
            FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="none")
        )
        ax.text(
            x0 + w / 2, y0 + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, linespacing=1.4
        )

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))

    box(1, 18, 15, 11, "Cửa sổ 2,56 s\n9 kênh × 128\nB×9×128", LIGHT, INK)
    arrow(16.8, 23.5, 20, 23.5)
    box(
        20.5,
        14,
        31,
        19,
        "Bộ trích xuất CNN 1D\nConv1d 9→32, k=5, BN, ReLU\nConv1d 32→64, k=5, BN, ReLU\nMaxPool 2, Dropout 0,3",
        TEAL,
    )
    arrow(52.3, 23.5, 55, 23.5)
    ax.text(55.6, 26.5, "B×64×64", ha="center", fontsize=10.5, color=GREY)
    box(60, 35, 34, 8, "M0: trung bình theo thời gian", "#8A949E")
    box(60, 19.5, 34, 8, "M1: Conv1d 1×1 64→192→64, GAP", "#9C8F66")
    box(60, 4, 34, 8, "F, A1, A2: GRU 64, trạng thái cuối", ORANGE)
    for yy in (39, 23.5, 8):
        arrow(55, 23.5, 59.5, yy)
        arrow(94.8, yy, 101, 23.5)
    box(101.5, 18.5, 11, 10, "Linear\n64→6", TEAL)
    arrow(113.3, 23.5, 116.5, 23.5)
    box(117, 18.5, 12, 10, "6 logits\n→ nhãn", LIGHT, INK)
    ax.text(
        1,
        0.5,
        "A1 đặt 0 cho 3 kênh con quay, A2 đặt 0 cho 3 kênh gia tốc toàn phần (sau chuẩn hóa, trước CNN)",
        fontsize=11,
        color=INK,
    )
    save(out, fig, "f04_kien_truc")


def pilot_scores(exp, out):
    pil = rows(exp / "phase2/pilot_runs.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    combos = [("0.0003", "0.1"), ("0.0003", "0.3"), ("0.001", "0.1"), ("0.001", "0.3")]
    lbl = [
        f"lr {vn(float(a), 4) if a == '0.0003' else vn(float(a), 3)}\ndropout {vn(float(b), 1)}"
        for a, b in combos
    ]
    for j, v in enumerate(["M0", "M1", "F"]):
        vals = [
            next(
                float(r["val_macro_f1"])
                for r in pil
                if r["variant"] == v and r["lr"] == a and r["dropout"] == b
            )
            for a, b in combos
        ]
        ax.plot(range(4), vals, "o-", color=VCOL[v], label=VNAME[v], lw=1.6)
    sel = {
        (r["lr"], r["dropout"]): float(r["mean_val_macro_f1"])
        for r in rows(exp / "phase2/pilot_selection.csv")
    }
    ax.plot(range(4), [sel[c] for c in combos], "s--", color=INK, label="Trung bình 3 kiến trúc", lw=1.2)
    selected = max(sel, key=sel.get)
    index = combos.index(selected)
    ax.axvspan(index - 0.4, index + 0.4, color=LIGHT, zorder=0)
    ax.set_xticks(range(4), lbl, fontsize=10)
    ax.set_ylabel("Macro-F1 xác thực")
    comma_axis(ax, d=3)
    ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(out, fig, "f05_pilot")


def learning_curves(exp, out):
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.2), sharey=True)
    best = {(r["variant"], r["seed"]): int(r["best_epoch"]) for r in rows(exp / "phase2/main_runs.csv")}
    for ax, v in zip(axes, VARS):
        for s, ls in zip(SEEDS, ("-", "--", ":")):
            ep = rows(exp / f"phase2/main/{v}_{s}/epochs.csv")
            e = [int(r["epoch"]) for r in ep]
            f = [float(r["val_macro_f1"]) for r in ep]
            ax.plot(e, f, ls, color=VCOL[v], lw=1.3, label=f"seed {s}")
            b = best[(v, s)]
            ax.plot(b, f[b - 1], "o", color=INK, ms=4)
        if v == "A2":
            ax.axvline(60, color=ORANGE, lw=0.8, ls="-.")
            ax.text(58, 0.62, "trần 60", ha="right", fontsize=9, color=ORANGE)
        ax.set_title(VNAME[v], fontsize=12)
        ax.set_xlabel("Epoch")
        ax.set_xlim(0, 62 if v == "A2" else 30)
    axes[0].set_ylabel("Macro-F1 xác thực")
    axes[0].set_ylim(0.6, 1.0)
    comma_axis(axes[0], d=1)
    axes[0].legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    save(out, fig, "f06_duong_hoc")


def loss_f38(exp, out):
    ep = rows(exp / "phase2/main/F_38/epochs.csv")
    e = [int(r["epoch"]) for r in ep]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.plot(e, [float(r["train_loss"]) for r in ep], color=GREY, lw=1.6, label="Loss huấn luyện")
    ax.plot(e, [float(r["val_loss"]) for r in ep], color=ORANGE, lw=1.6, label="Loss xác thực")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy")
    comma_axis(ax, d=1)
    ax2 = ax.twinx()
    ax2.plot(e, [float(r["val_macro_f1"]) for r in ep], color=TEAL, lw=1.8, label="Macro-F1 xác thực")
    ax2.set_ylabel("Macro-F1", color=TEAL)
    ax2.spines["right"].set_visible(True)
    comma_axis(ax2, d=2)
    chosen_epoch = int(max(ep, key=lambda row: float(row["val_macro_f1"]))["epoch"])
    ax.axvline(chosen_epoch, color=INK, lw=0.8, ls="--")
    ax.text(chosen_epoch + 0.3, 0.45, f"checkpoint\nepoch {chosen_epoch}", fontsize=10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.15))
    save(out, fig, "f07_loss_F38")


def test_scores(exp, out):
    tr = {(r["variant"], r["seed"]): float(r["macro_f1"]) for r in rows(exp / "phase3/test_runs.csv")}
    tr2 = {
        (r["variant"], r["seed"]): float(r["macro_f1"]) for r in rows(exp / "kiem_tra_lap_lai/test_runs.csv")
    }
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, v in enumerate(VARS):
        a = [tr[(v, s)] for s in SEEDS]
        b = [tr2[(v, s)] for s in SEEDS]
        ax.bar(i - 0.18, np.mean(a), 0.34, color=VCOL[v])
        ax.bar(i + 0.18, np.mean(b), 0.34, color=VCOL[v], alpha=0.45)
        ax.scatter([i - 0.18] * 3, a, color=INK, s=14, zorder=3)
        ax.scatter([i + 0.18] * 3, b, color=INK, s=14, zorder=3, marker="x")
        ax.text(i - 0.18, max(a) + 0.006, vn(np.mean(a), 3), ha="center", fontsize=10.5, fontweight="bold")
    ax.set_xticks(range(5), [VNAME[v] for v in VARS], fontsize=10.5)
    ax.set_ylim(0.75, 0.97)
    ax.set_ylabel("Macro-F1 trên 9 người test")
    comma_axis(ax)
    ax.legend(
        handles=[
            Patch(color=GREY, label="Đợt chính, chấm là từng seed"),
            Patch(color=GREY, alpha=0.45, label="Đợt huấn luyện lại, dấu x là từng seed"),
        ],
        fontsize=10,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.13),
    )
    ax.grid(axis="y", color=LIGHT)
    ax.set_axisbelow(True)
    save(out, fig, "f08_ket_qua_test")


def paired_differences(exp, out):
    b1 = rows(exp / "phase3/paired_bootstrap.csv")
    b2 = rows(exp / "kiem_tra_lap_lai/paired_bootstrap.csv")
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    names = [r["comparison"].replace("-", " − ") for r in b1]
    for bb, off, c, lab in ((b1, -0.13, TEAL, "Đợt chính"), (b2, 0.13, ORANGE, "Đợt huấn luyện lại")):
        for i, r in enumerate(bb):
            y = len(bb) - 1 - i + off
            ax.plot([float(r["lower95"]), float(r["upper95"])], [y, y], color=c, lw=2.2)
            ax.plot(float(r["delta"]), y, "o", color=c, ms=6, label=lab if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.9)
    ax.axvline(0.01, color=GREY, lw=0.9, ls="--")
    ax.text(0.011, 3.45, "ngưỡng 0,01", fontsize=9.5, color=GREY)
    ax.set_yticks(range(4), names[::-1])
    ax.set_xlabel("Chênh lệch Macro-F1 (khoảng bootstrap 95% theo người)")
    comma_axis(ax, "x")
    ax.legend(fontsize=10, loc="upper right")
    save(out, fig, "f09_chenh_lech")


def f1_by_class(exp, out):
    per = defaultdict(list)
    for r in rows(exp / "phase3/test_classes.csv"):
        per[(r["variant"], r["activity"])].append(float(r["f1"]))
    M = np.array([[np.mean(per[(v, a)]) for v in VARS] for a in ACT_EN])
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#F3D6CC", "#FFFFFF", "#CFE5E2", TEAL])
    ax.imshow(M, cmap=cmap, vmin=0.55, vmax=1.0, aspect="auto")
    for i in range(6):
        for j in range(5):
            ax.text(
                j,
                i,
                vn(M[i, j], 3),
                ha="center",
                va="center",
                fontsize=11,
                color="white" if M[i, j] > 0.95 else INK,
            )
    ax.set_xticks(range(5), [VNAME[v] for v in VARS], fontsize=10)
    ax.set_yticks(range(6), ACT_VI)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(out, fig, "f10_f1_theo_lop")


def confusion_f(exp, out):
    pred = rows(exp / "phase3/test_predictions.csv")
    C = np.zeros((6, 6), int)
    for r in pred:
        a = int(r["actual_id"]) - 1
        for s in SEEDS:
            C[a, int(r[f"F_{s}"]) - 1] += 1
    R = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.imshow(
        R, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#FFFFFF", TEAL]), vmin=0, vmax=1
    )
    for i in range(6):
        for j in range(6):
            if C[i, j]:
                ax.text(
                    j,
                    i,
                    f"{vn(100 * R[i, j], 1)}%",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if R[i, j] > 0.6 else INK,
                )
    ax.set_xticks(range(6), ACT_VI, rotation=30, ha="right", fontsize=10.5)
    ax.set_yticks(range(6), ACT_VI, fontsize=10.5)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(out, fig, "f11_nham_lan_F")
    (out / "confusion_F.json").write_text(json.dumps({"confusion_F_3seed": C.tolist()}), encoding="utf-8")


def scores_per_person(exp, out):
    ts = defaultdict(list)
    for r in rows(exp / "phase3/test_subjects.csv"):
        ts[(r["variant"], int(r["person"]))].append(float(r["macro_f1"]))
    people = sorted({p for _, p in ts})
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(people))
    for k, v in enumerate(["M0", "M1", "F"]):
        ax.bar(x + (k - 1) * 0.26, [np.mean(ts[(v, p)]) for p in people], 0.26, color=VCOL[v], label=VNAME[v])
    ax.set_xticks(x, [f"Người {p}" for p in people], fontsize=10)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Macro-F1 (TB 3 seed)")
    comma_axis(ax, d=1)
    ax.legend(ncol=3, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.grid(axis="y", color=LIGHT)
    ax.set_axisbelow(True)
    save(out, fig, "f12_theo_nguoi")


def latency(exp, out):
    sm = {r["variant"]: r for r in rows(exp / "phase3/test_summary.csv")}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for v in VARS:
        r = sm[v]
        ax.scatter(
            float(r["median_ms"]),
            float(r["macro_f1"]),
            s=int(r["params"]) / 120,
            color=VCOL[v],
            alpha=0.9,
            edgecolor="white",
        )
        ax.annotate(
            VNAME[v],
            (float(r["median_ms"]), float(r["macro_f1"])),
            xytext=(10, 6),
            textcoords="offset points",
            fontsize=10,
        )
    ax.set_xlabel("Độ trễ trung vị trên CPU, batch 1 (ms)")
    ax.set_ylabel("Macro-F1 test")
    ax.set_xlim(0, 2.9)
    comma_axis(ax)
    comma_axis(ax, "x", 1)
    ax.text(
        0.02, 0.03, "Kích thước điểm tỷ lệ với số tham số", transform=ax.transAxes, fontsize=9.5, color=GREY
    )
    save(out, fig, "f13_chat_luong_do_tre")


def standing_examples(data, exp, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    xte, yte, people = read_original(data, "test")
    t = np.arange(128) / 50
    names_pred = {r["line"]: r for r in rows(exp / "phase3/test_predictions.csv")}
    for ax, line in zip(axes, (305, 1)):
        i = line - 1
        title = f"Dòng test {line}, người {people[i]}, nhãn {ACT_VI[yte[i]]}"
        for c, cl in zip(range(3), (TEAL, ORANGE, GREY)):
            ax.plot(t, xte[i, 3 + c], color=cl, lw=1.4, label=f"total_acc_{'xyz'[c]}")
        p = names_pred[str(line)]
        guess = [ACT_VI[int(p[f"F_{s}"]) - 1] for s in SEEDS]
        ax.set_title(title + "\nF dự đoán theo seed 38, 53, 91: " + ", ".join(guess), fontsize=11.5)
        ax.set_xlabel("Thời gian (s)")
    axes[0].set_ylabel("Gia tốc toàn phần (g)")
    axes[0].legend(fontsize=9.5, loc="center right")
    axes[0].set_ylim(-0.4, 1.15)
    fig.tight_layout()
    save(out, fig, "f14_vi_du_loi")


def main(project, out, screenshot=None):
    out.mkdir(parents=True, exist_ok=True)
    data = project / "data/UCI HAR Dataset"
    exp = project / "experiments"
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "axes.edgecolor": "#5B6670",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "legend.frameon": False,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "savefig.transparent": False,
            "axes.formatter.use_locale": False,
        }
    )

    class_distribution(exp, out)
    windows_per_person(exp, out)
    signal_examples(data, out)
    architecture(out)
    pilot_scores(exp, out)
    learning_curves(exp, out)
    loss_f38(exp, out)
    test_scores(exp, out)
    paired_differences(exp, out)
    f1_by_class(exp, out)
    confusion_f(exp, out)
    scores_per_person(exp, out)
    latency(exp, out)
    standing_examples(data, exp, out)
    if screenshot is not None:
        with Image.open(screenshot) as image:
            image.save(out / "f15_demo.png")
    print(f"Đã lưu hình tại {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Thư mục gốc của đồ án")
    parser.add_argument("out", type=Path, help="Thư mục nhận hình")
    parser.add_argument("screenshot", type=Path, nargs="?", help="Ảnh chụp demo để tạo hình 15")
    args = parser.parse_args()
    main(args.project, args.out, args.screenshot)
