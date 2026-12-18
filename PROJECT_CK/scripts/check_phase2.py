"""Đối chiếu Macro-F1 xác thực và vẽ đường học cho 15 lượt chính."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from checkpoints import load_model, read_lock
from har_data import split_digest
from models import SIZES
from phase2 import load_data, write_csv
from sklearn.metrics import f1_score


def audit(root, out, manifest_path):
    torch.set_num_threads(4)
    manifest = json.loads(manifest_path.read_text())
    data = load_data(root, manifest, torch.device("cpu"))
    x, y = data["validation"]
    chosen = json.loads((out / "selected_config.json").read_text())
    seeds = (38, 53, 91)
    locks = read_lock(out, {f"{variant}_{seed}" for variant in SIZES for seed in seeds})
    digest = split_digest(manifest)
    paired, reloaded = [], []
    fig, axes = plt.subplots(len(SIZES), 2, figsize=(10, 12), layout="constrained", sharex=True)
    for row, variant in enumerate(SIZES):
        for seed in seeds:
            path = out / "main" / f"{variant}_{seed}"
            result = json.loads((path / "result.json").read_text())
            with (path / "epochs.csv").open(newline="") as stream:
                history = list(csv.DictReader(stream))
            scores = [float(r["val_macro_f1"]) for r in history]
            best_index = int(np.argmax(scores))
            model, epoch = load_model(out, locks[path.name], digest)
            if (
                result["epochs"] != len(history)
                or result["best_epoch"] != best_index + 1
                or epoch != best_index + 1
                or result["lr"] != chosen["lr"]
                or result["dropout"] != chosen["dropout"]
            ):
                raise ValueError(f"{path}: epoch hoặc cấu hình khác kết quả đã lưu")
            with torch.inference_mode():
                pred = torch.cat([model(batch).argmax(1) for batch in x.split(128)]).numpy()
            score = f1_score(y.numpy(), pred, labels=range(6), average="macro", zero_division=0)
            reloaded.append(
                dict(
                    variant=variant,
                    seed=seed,
                    gpu_logged=scores[best_index],
                    cpu_reloaded=score,
                    difference=score - scores[best_index],
                )
            )
            epochs = range(1, len(scores) + 1)
            color = {38: "tab:blue", 53: "tab:orange", 91: "tab:green"}[seed]
            axes[row, 0].plot(epochs, [float(r["train_loss"]) for r in history], color=color, alpha=0.75)
            axes[row, 0].plot(epochs, [float(r["val_loss"]) for r in history], color=color, linestyle=":")
            axes[row, 1].plot(epochs, scores, color=color, label=f"seed {seed}")
        axes[row, 0].set_ylabel(variant)
    axes[0, 0].set_title("Loss · train (solid), validation (dotted)")
    axes[0, 1].set_title("Validation Macro-F1")
    axes[0, 1].legend()
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    fig.savefig(out / "main_curves.png", dpi=160)
    plt.close(fig)
    write_csv(out / "checkpoint_audit.csv", reloaded)
    for variant in ("M0", "M1", "A1", "A2"):
        for seed in seeds:
            scores = {r["variant"]: r["gpu_logged"] for r in reloaded if r["seed"] == seed}
            paired.append(dict(comparison=f"F-{variant}", seed=seed, delta=scores["F"] - scores[variant]))
    write_csv(out / "validation_deltas.csv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase1/split_manifest.json"))
    args = parser.parse_args()
    audit(args.data, args.out, args.manifest)
