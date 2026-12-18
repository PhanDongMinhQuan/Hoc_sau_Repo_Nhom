"""Saliency gradient × đầu vào của F CNN-GRU trên tập kiểm tra, tập trung vào cặp ngồi và đứng.

Với mỗi cửa sổ test, lấy gradient của logit lớp thật theo đầu vào đã chuẩn hóa, nhân với chính đầu vào,
lấy trị tuyệt đối. Tổng theo thời gian cho mức đóng góp của từng kênh; chia cho tổng 9 kênh để ra tỷ lệ.
Trung bình qua cửa sổ của từng hoạt động và qua 3 checkpoint F của đợt chính. Đây là phân tích sau cùng,
không dùng để chọn mô hình.

Chạy từ PROJECT_CK:
    python scripts/saliency.py "data/UCI HAR Dataset" experiments/reproduction/saliency experiments/reproduction/hinh
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from checkpoints import load_model, read_lock
from har_data import CHANNELS, check_test_subjects, read_original, split_digest, standardize
from phase2 import write_csv, write_json

ACT_VI = ["Đi bộ", "Lên cầu thang", "Xuống cầu thang", "Ngồi", "Đứng", "Nằm"]
CH_VI = [
    "GT cơ thể x",
    "GT cơ thể y",
    "GT cơ thể z",
    "GT toàn phần x",
    "GT toàn phần y",
    "GT toàn phần z",
    "Con quay x",
    "Con quay y",
    "Con quay z",
]
SEEDS = (38, 53, 91)


def attribution(model, x, y):
    """Lấy gradient theo đầu vào của logit lớp thật, không tích lũy gradient trọng số."""
    x = x.detach().requires_grad_(True)
    true_logits = model(x).gather(1, y[:, None])
    (gradient,) = torch.autograd.grad(true_logits.sum(), x)
    return (gradient * x.detach()).abs().numpy()


def run(root, out, fig_dir, manifest_path):
    torch.manual_seed(0)
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    folder = Path("experiments/phase2")
    locks = read_lock(folder)
    digest = split_digest(manifest)
    raw, y, people = read_original(root, "test")
    check_test_subjects(people, manifest)
    x = torch.from_numpy(standardize(raw, manifest))
    yt = torch.from_numpy(y).long()
    per_seed, time_profile = [], []
    for seed in SEEDS:
        model, _ = load_model(folder, locks[f"F_{seed}"], digest)
        attr = np.concatenate([attribution(model, xb, yb) for xb, yb in zip(x.split(256), yt.split(256))])
        by_channel = attr.sum(-1)
        total = by_channel.sum(1, keepdims=True)
        if not np.isfinite(total).all() or (total == 0).any():
            raise ValueError(f"F_{seed}: tổng saliency của một cửa sổ bằng 0 hoặc không hữu hạn")
        share = by_channel / total
        per_seed.append(np.stack([share[y == k].mean(0) for k in range(6)]))
        time_profile.append(np.stack([attr[y == k][:, 3:6].sum(1).mean(0) for k in (3, 4)]))
    share = np.mean(per_seed, 0)
    profile = np.mean(time_profile, 0)
    rows = []
    for k in range(6):
        for c in range(9):
            rows.append(
                dict(
                    activity=k + 1,
                    channel=CHANNELS[c],
                    share=share[k, c],
                    sd_over_seeds=np.std([p[k, c] for p in per_seed], ddof=1),
                )
            )
    write_csv(out / "ty_le_theo_kenh.csv", rows)
    groups = {"body_acc": slice(0, 3), "total_acc": slice(3, 6), "body_gyro": slice(6, 9)}
    write_json(
        out / "tom_tat.json",
        dict(
            method="|gradient x input| of true-class logit, summed over time",
            checkpoints=[f"F_{s}" for s in SEEDS],
            windows=int(len(y)),
            last_half_second_share={
                "sitting": float(profile[0, -25:].sum() / profile[0].sum()),
                "standing": float(profile[1, -25:].sum() / profile[1].sum()),
            },
            group_share={
                str(k + 1): {g: float(share[k, s].sum()) for g, s in groups.items()} for k in range(6)
            },
        ),
    )

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    a.imshow(share * 100, cmap="BuGn", aspect="auto", vmin=0)
    a.set_xticks(range(9), CH_VI, rotation=35, ha="right")
    a.set_yticks(range(6), ACT_VI)
    for k in range(6):
        for c in range(9):
            v = share[k, c] * 100
            a.text(
                c,
                k,
                f"{v:.0f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if v > share.max() * 60 else "#1F2933",
            )
    a.set_title("Tỷ trọng saliency theo kênh (%)")
    for c in (2.5, 5.5):
        a.axvline(c, color="white", lw=2)
    t = np.arange(128) / 50
    for k, (col, name) in enumerate((("#0F5E63", "Ngồi"), ("#C8553D", "Đứng"))):
        b.plot(t, profile[k], color=col, lw=2, label=name)
    b.set(
        xlabel="Thời gian trong cửa sổ, giây",
        ylabel="|gradient × đầu vào|, ba kênh GT toàn phần",
        title="Gia tốc toàn phần theo thời gian",
    )
    b.legend()
    fig.savefig(fig_dir / "f16_saliency.png", facecolor="white")
    plt.close(fig)
    print("saved", fig_dir / "f16_saliency.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("fig", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase1/split_manifest.json"))
    args = parser.parse_args()
    run(args.data, args.out, args.fig, args.manifest)
