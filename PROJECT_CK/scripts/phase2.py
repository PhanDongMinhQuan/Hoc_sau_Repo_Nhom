"""Dò siêu tham số trên validation, huấn luyện ba seed và khóa 15 checkpoint."""

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from checkpoints import read_rows
from har_data import development_masks, read_original, split_digest, standardize
from models import MODEL_SIZES, SIZES, HARModel
from sklearn.metrics import f1_score
from torch import nn


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_data(root, manifest, device):
    signals, labels, people = read_original(root, "train")
    masks = development_masks(people, manifest)
    inputs = standardize(signals, manifest)
    return {
        name: (torch.from_numpy(inputs[mask]).to(device), torch.from_numpy(labels[mask]).long().to(device))
        for name, mask in masks.items()
    }


def replace_file(tmp, path):
    for attempt in range(8):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(0.2 * 2**attempt, 2))


def save_pt(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    replace_file(tmp, path)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    replace_file(tmp, path)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    replace_file(tmp, path)


def lock_checkpoints(out, runs):
    rows = []
    for run in runs:
        name = f"{run['variant']}_{run['seed']}"
        path = out / "main" / name / "best.pt"
        rows.append(
            dict(
                run=name,
                checkpoint=path.relative_to(out).as_posix(),
                bytes=str(path.stat().st_size),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest().upper(),
            )
        )
    rows.sort(key=lambda row: row["run"])
    lock = out / "main_checkpoints.csv"
    if lock.exists():
        with lock.open(encoding="utf-8-sig", newline="") as stream:
            if list(csv.DictReader(stream)) != rows:
                raise ValueError("Trọng số khác danh mục checkpoint đã khóa")
    else:
        write_csv(lock, rows)


def completed_run(path, config):
    """Chỉ dùng lại một lượt khi log, kết quả và checkpoint cùng chỉ đến epoch tốt nhất."""
    result = json.loads((path / "result.json").read_text())
    if not (path / "best.pt").is_file() or not (path / "epochs.csv").is_file():
        raise ValueError(f"{path}: thiếu trọng số hoặc log, hãy chọn thư mục mới")
    history = read_rows(path / "epochs.csv")
    if not history or [int(r["epoch"]) for r in history] != list(range(1, result["epochs"] + 1)):
        raise ValueError(f"{path}: log epoch không đầy đủ")
    best = max(history, key=lambda row: float(row["val_macro_f1"]))
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    if (
        state["config"] != config
        or state["epoch"] != result["best_epoch"]
        or result["best_epoch"] != int(best["epoch"])
        or result["val_macro_f1"] != float(best["val_macro_f1"])
        or any(result[k] != config[k] for k in ("variant", "seed", "lr", "dropout"))
    ):
        raise ValueError(f"{path}: checkpoint, cấu hình và log không cùng lượt chạy")
    return result


def train(path, variant, lr, dropout, seed, limit, data, manifest_hash):
    path.mkdir(parents=True, exist_ok=True)
    config = dict(
        variant=variant,
        lr=lr,
        dropout=dropout,
        seed=seed,
        max_epochs=limit,
        batch=128,
        clip_norm=1,
        weight_decay=1e-4,
        patience=8,
        split_sha256=manifest_hash,
    )
    config_path = path / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f"{path}: cấu hình đã lưu khác lượt hiện tại")
    elif any((path / file).exists() for file in ("resume.pt", "best.pt", "result.json", "epochs.csv")):
        raise ValueError(f"{path}: thiếu cấu hình của lượt đã lưu")
    else:
        write_json(config_path, config)

    if (path / "result.json").exists():
        result = completed_run(path, config)
        print(f"Dùng lại lượt đã xong: {path}", flush=True)
        return result
    x, y = data["train"]
    xv, yv = data["validation"]
    device = x.device
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = HARModel(variant, dropout).to(device)
    params = sum(p.numel() for p in model.parameters())
    assert params == MODEL_SIZES[variant]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    criterion = nn.CrossEntropyLoss()
    history, best, best_epoch, started = [], -1.0, 0, now()
    best_state = None
    latest = path / "resume.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if (saved["cuda_rng"] is not None) != (device.type == "cuda"):
            raise ValueError(f"{path}: cần tiếp tục trên cùng loại thiết bị")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        generator.set_state(saved["order_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        history, best, best_epoch, started = (saved[k] for k in ("history", "best", "best_epoch", "started"))
        best_state = saved.get("best_state")
        if best_state is None:
            best_state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        if best_state["epoch"] != best_epoch or best_state["config"] != config:
            raise ValueError("Checkpoint tốt nhất khác trạng thái đang phục hồi")
        # Có thể tiến trình cũ dừng ngay sau khi ghi resume.pt và trước khi ghi CSV.
        write_csv(path / "epochs.csv", history)
    for epoch in range(len(history) + 1, limit + 1):
        if history and epoch - 1 - best_epoch >= config["patience"]:
            break
        tick = time.perf_counter()
        model.train()
        loss_sum = 0.0
        rate = opt.param_groups[0]["lr"]
        for indices in torch.randperm(len(y), generator=generator).split(config["batch"]):
            indices = indices.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x[indices]), y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["clip_norm"])
            opt.step()
            loss_sum += loss.item() * len(indices)
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(b) for b in xv.split(config["batch"])])
            val_loss = criterion(logits, yv).item()
            score = f1_score(
                yv.cpu().numpy(),
                logits.argmax(1).cpu().numpy(),
                labels=range(6),
                average="macro",
                zero_division=0,
            )
        if not np.isfinite([loss_sum, val_loss, score]).all():
            raise ValueError(f"{path}: loss hoặc Macro-F1 không hữu hạn ở epoch {epoch}")
        scheduler.step(score)
        if score > best:
            best, best_epoch = float(score), epoch
            best_state = dict(model=copy.deepcopy(model.state_dict()), config=config, epoch=epoch)
        history.append(
            dict(
                epoch=epoch,
                lr=rate,
                train_loss=loss_sum / len(y),
                val_loss=val_loss,
                val_macro_f1=float(score),
                seconds=time.perf_counter() - tick,
            )
        )
        save_pt(
            latest,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                order_rng=generator.get_state(),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                history=history,
                best=best,
                best_epoch=best_epoch,
                started=started,
                best_state=best_state,
            ),
        )
        write_csv(path / "epochs.csv", history)
    save_pt(path / "best.pt", best_state)
    result = dict(
        variant=variant,
        seed=seed,
        lr=lr,
        dropout=dropout,
        epochs=len(history),
        best_epoch=best_epoch,
        val_macro_f1=best,
        parameters=params,
        epoch_seconds=sum(row["seconds"] for row in history),
        started=started,
        ended=now(),
    )
    write_json(path / "result.json", result)
    latest.unlink(missing_ok=True)
    print(path.name, result["best_epoch"], round(best, 5), flush=True)
    return result


def run(root, out, manifest_path):
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    manifest = json.loads(manifest_path.read_text())
    digest = split_digest(manifest)
    environment = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if device.type == "cuda" else platform.processor(),
        cuda=torch.version.cuda,
        split_sha256=digest,
    )
    environment_path = out / "environment.json"
    if environment_path.exists() and json.loads(environment_path.read_text()) != environment:
        raise ValueError("Môi trường hoặc cách chia đã thay đổi. Hãy dùng thư mục đầu ra mới.")
    data = load_data(root, manifest, device)
    write_json(environment_path, environment)
    pilots, choices = [], []
    for lr in (0.0003, 0.001):
        for dropout in (0.1, 0.3):
            group = []
            for variant in ("M0", "M1", "F"):
                folder = out / "pilots" / f"{variant}_{lr}_{dropout}"
                group.append(train(folder, variant, lr, dropout, 17, 20, data, digest))
            pilots.extend(group)
            choices.append(
                dict(
                    lr=lr,
                    dropout=dropout,
                    mean_val_macro_f1=float(np.mean([r["val_macro_f1"] for r in group])),
                )
            )
    write_csv(out / "pilot_runs.csv", pilots)
    write_csv(out / "pilot_selection.csv", choices)
    choice = max(choices, key=lambda r: (r["mean_val_macro_f1"], -r["lr"], -r["dropout"]))
    write_json(out / "selected_config.json", choice)
    main = []
    for seed in (38, 53, 91):
        for variant in SIZES:
            main.append(
                train(
                    out / "main" / f"{variant}_{seed}",
                    variant,
                    choice["lr"],
                    choice["dropout"],
                    seed,
                    60,
                    data,
                    digest,
                )
            )
            write_csv(out / "main_runs.csv", main)
    summary = []
    for variant in SIZES:
        scores = [r["val_macro_f1"] for r in main if r["variant"] == variant]
        summary.append(
            dict(variant=variant, mean=float(np.mean(scores)), sample_std=float(np.std(scores, ddof=1)))
        )
    write_csv(out / "validation_summary.csv", summary)
    lock_checkpoints(out, main)
    # Chốt ví dụ minh họa theo xác thực trước khi bước đánh giá đọc tập test.
    selected = max(main, key=lambda row: row["val_macro_f1"])
    fields = ("variant", "seed", "best_epoch", "val_macro_f1")
    write_json(out / "demo_selection.json", {key: str(selected[key]) for key in fields})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase1/split_manifest.json"))
    args = parser.parse_args()
    run(args.data, args.out, args.manifest)
