"""Run the registered validation pilots and three-seed UCI HAR experiments."""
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
from sklearn.metrics import f1_score
from torch import nn

from har_data import CHANNELS, read_original
from phase1 import baseline

SIZES = {"M0": 12358, "M1": 37190, "F": 37318, "A1": 37318, "A2": 37318}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class HARModel(nn.Module):
    def __init__(self, variant, dropout):
        super().__init__()
        self.variant = variant
        base = baseline(dropout)
        self.encoder = base[:8]
        self.head = base[-1]
        if variant == "M1":
            self.temporal = nn.Sequential(nn.Conv1d(64, 192, 1), nn.ReLU(),
                                          nn.Conv1d(192, 64, 1), nn.ReLU())
        elif variant != "M0":
            self.temporal = nn.GRU(64, 64, batch_first=True)

    def forward(self, x):
        if self.variant in ("A1", "A2"):
            x = x.clone()
            start = 6 if self.variant == "A1" else 3
            x[:, start:start+3] = 0
        features = self.encoder(x)
        if self.variant == "M0":
            pooled = features.mean(-1)
        elif self.variant == "M1":
            pooled = self.temporal(features).mean(-1)
        else:
            _, state = self.temporal(features.transpose(1, 2).contiguous())
            pooled = state[-1]
        return self.head(pooled)


def load_data(root, manifest, device):
    x, y, people = read_original(root, "train")
    if manifest["channels"] != CHANNELS:
        raise ValueError("Unexpected channel order")
    mean = np.asarray(manifest["mean"], dtype=np.float32)[None, :, None]
    std = np.maximum(np.asarray(manifest["std"], dtype=np.float32), 1e-8)[None, :, None]
    x = (x - mean) / std
    result = {}
    for name in ("train", "validation"):
        split = manifest["splits"][name]
        use = np.isin(people, split["subjects"])
        if use.sum() != split["after"]:
            raise ValueError("Number of rows differs from audited manifest")
        result[name] = (torch.from_numpy(x[use]).to(device), torch.from_numpy(y[use]).long().to(device))
    return result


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
        path = out/"main"/name/"best.pt"
        rows.append(dict(run=name, checkpoint=path.relative_to(out).as_posix(),
                         bytes=str(path.stat().st_size),
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest().upper()))
    rows.sort(key=lambda row: row["run"])
    lock = out/"main_checkpoints.csv"
    if lock.exists():
        with lock.open(encoding="utf-8-sig", newline="") as stream:
            if list(csv.DictReader(stream)) != rows:
                raise ValueError("Saved weights differ from the existing checkpoint lock")
    else:
        write_csv(lock, rows)


def train(path, variant, lr, dropout, seed, limit, data, manifest_hash):
    path.mkdir(parents=True, exist_ok=True)
    config = dict(variant=variant, lr=lr, dropout=dropout, seed=seed, max_epochs=limit,
                  batch=128, clip_norm=1, weight_decay=1e-4, patience=8, split_sha256=manifest_hash)
    if (path/"config.json").exists() and json.loads((path/"config.json").read_text()) != config:
        raise ValueError(f"Config mismatch in {path}")
    write_json(path/"config.json", config)
    if (path/"result.json").exists():
        return json.loads((path/"result.json").read_text())
    x, y = data["train"]
    xv, yv = data["validation"]
    device = x.device
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = HARModel(variant, dropout).to(device)
    params = sum(p.numel() for p in model.parameters())
    assert params == SIZES[variant]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    criterion = nn.CrossEntropyLoss()
    history, best, best_epoch, started = [], -1., 0, now()
    best_state = None
    latest = path/"resume.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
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
            best_state = torch.load(path/"best.pt", map_location="cpu", weights_only=True)
        if best_state["epoch"] != best_epoch or best_state["config"] != config:
            raise ValueError("Best checkpoint does not match the saved training state")
    for epoch in range(len(history)+1, limit+1):
        if history and epoch-1-best_epoch >= 8:
            break
        tick = time.perf_counter()
        model.train()
        loss_sum = 0.
        rate = opt.param_groups[0]["lr"]
        for indices in torch.randperm(len(y), generator=generator).split(128):
            indices = indices.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x[indices]), y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            loss_sum += loss.item()*len(indices)
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(b) for b in xv.split(128)])
            val_loss = criterion(logits, yv).item()
            score = f1_score(yv.cpu().numpy(), logits.argmax(1).cpu().numpy(),
                             labels=range(6), average="macro", zero_division=0)
        scheduler.step(score)
        if score > best:
            best, best_epoch = float(score), epoch
            best_state = dict(model=copy.deepcopy(model.state_dict()), config=config, epoch=epoch)
        history.append(dict(epoch=epoch, lr=rate, train_loss=loss_sum/len(y), val_loss=val_loss,
                            val_macro_f1=float(score), seconds=time.perf_counter()-tick))
        save_pt(latest, dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                             order_rng=generator.get_state(), cpu_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state() if device.type=="cuda" else None,
                             history=history, best=best, best_epoch=best_epoch, started=started,
                             best_state=best_state))
        write_csv(path/"epochs.csv", history)
    write_csv(path/"epochs.csv", history)
    save_pt(path/"best.pt", best_state)
    result = dict(variant=variant, seed=seed, lr=lr, dropout=dropout, epochs=len(history),
                  best_epoch=best_epoch, val_macro_f1=best, parameters=params,
                  epoch_seconds=sum(row["seconds"] for row in history), started=started, ended=now())
    write_json(path/"result.json", result)
    latest.unlink(missing_ok=True)
    print(path.name, result["best_epoch"], round(best, 5), flush=True)
    return result


def run(root, out, manifest_path):
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    manifest = json.loads(manifest_path.read_text())
    # Hash semantic content so Windows and Linux line endings give the same identity.
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    data = load_data(root, manifest, device)
    write_json(out/"environment.json", dict(python=platform.python_version(), torch=str(torch.__version__),
               device=torch.cuda.get_device_name() if device.type=="cuda" else platform.processor(),
               cuda=torch.version.cuda, split_sha256=digest))
    pilots, choices = [], []
    for lr in (0.0003, 0.001):
        for dropout in (0.1, 0.3):
            group = []
            for variant in ("M0", "M1", "F"):
                folder = out/"pilots"/f"{variant}_{lr}_{dropout}"
                group.append(train(folder, variant, lr, dropout, 17, 20, data, digest))
            pilots.extend(group)
            choices.append(dict(lr=lr, dropout=dropout, mean_val_macro_f1=float(np.mean(
                [r["val_macro_f1"] for r in group]))))
    write_csv(out/"pilot_runs.csv", pilots)
    write_csv(out/"pilot_selection.csv", choices)
    choice = max(choices, key=lambda r: (r["mean_val_macro_f1"], -r["lr"], -r["dropout"]))
    write_json(out/"selected_config.json", choice)
    main = []
    for seed in (38, 53, 91):
        for variant in SIZES:
            main.append(train(out/"main"/f"{variant}_{seed}", variant, choice["lr"], choice["dropout"],
                              seed, 60, data, digest))
            write_csv(out/"main_runs.csv", main)
    summary = []
    for variant in SIZES:
        scores = [r["val_macro_f1"] for r in main if r["variant"] == variant]
        summary.append(dict(variant=variant, mean=float(np.mean(scores)), sample_std=float(np.std(scores, ddof=1))))
    write_csv(out/"validation_summary.csv", summary)
    lock_checkpoints(out, main)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase1/split_manifest.json"))
    args = parser.parse_args()
    run(args.data, args.out, args.manifest)
