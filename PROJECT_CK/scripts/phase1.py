"""Chia dữ liệu và chạy thử CNN-GAP ba epoch trước khi dò siêu tham số."""

import argparse
import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
import torch
from har_data import prepare
from models import baseline
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def run(data_root, out):
    start = datetime.now().astimezone()
    config = dict(seed=17, lr=0.001, dropout=0.1, weight_decay=0.0001, batch=128, epochs=3)
    splits = prepare(data_root, out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config["seed"])
    torch.set_num_threads(4)
    batches = {}
    for name, (x, y) in splits.items():
        dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y).long())
        batches[name] = DataLoader(
            dataset,
            batch_size=config["batch"],
            shuffle=name == "train",
            generator=torch.Generator().manual_seed(config["seed"]),
        )
    model = baseline(config["dropout"]).to(device)
    params = sum(p.numel() for p in model.parameters())
    assert params == 12358
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    criterion = nn.CrossEntropyLoss()
    best = -1
    with (out / "smoke_epochs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_macro_f1", "seconds"])
        for epoch in range(1, config["epochs"] + 1):
            tick = time.perf_counter()
            model.train()
            total = 0
            for x, y in batches["train"]:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(y)
            model.eval()
            predictions, val_loss = [], 0
            with torch.inference_mode():
                for x, y in batches["validation"]:
                    logits = model(x.to(device))
                    val_loss += criterion(logits, y.to(device)).item() * len(y)
                    predictions.extend(logits.argmax(1).cpu().tolist())
            score = f1_score(
                splits["validation"][1], predictions, average="macro", labels=range(6), zero_division=0
            )
            scheduler.step(score)
            if score > best:
                best, best_epoch = score, epoch
                torch.save(
                    dict(
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        scheduler=scheduler.state_dict(),
                        epoch=epoch,
                        config=config,
                        cpu_rng=torch.get_rng_state(),
                        loader_rng=batches["train"].generator.get_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                    ),
                    out / "M0_smoke.pt",
                )
                reference = predictions[:8]
            writer.writerow(
                [
                    epoch,
                    total / len(batches["train"].dataset),
                    val_loss / len(batches["validation"].dataset),
                    score,
                    time.perf_counter() - tick,
                ]
            )
            stream.flush()
    restored = baseline(config["dropout"]).to(device).eval()
    restored.load_state_dict(torch.load(out / "M0_smoke.pt", map_location=device, weights_only=True)["model"])
    with torch.inference_mode():
        logits = restored(torch.from_numpy(splits["validation"][0][:8]).to(device))
    assert list(logits.shape) == [8, 6] and logits.argmax(1).tolist() == reference
    info = dict(
        start=start.isoformat(),
        end=datetime.now().astimezone().isoformat(),
        config=config,
        device=str(device),
        hardware=torch.cuda.get_device_name() if device.type == "cuda" else platform.processor(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        params=params,
        best_epoch=best_epoch,
        best_val_macro_f1=best,
        checkpoint_verified_samples=8,
    )
    (out / "run.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
